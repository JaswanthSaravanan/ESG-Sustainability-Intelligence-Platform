"""Web Scraping Agent.
Respects robots.txt and per-domain rate limits, handles pagination and hydrated JS data,
and records URLs, publication dates, content hashes, and retrieval timestamps.
"""

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from database.db import record_llm_tool_call

# Per-domain last-request timestamp to enforce rate limits politely
_DOMAIN_LAST_FETCH: Dict[str, float] = {}
DEFAULT_MIN_DELAY_SEC = 1.0
USER_AGENT = "ESGSustainabilityPlatformBot/1.0 (+https://github.com/esg-platform)"


def _check_robots_and_delay(url: str) -> tuple:
    """Check robots.txt permission and crawl-delay for the target domain."""
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    try:
        resp = requests.get(robots_url, headers={"User-Agent": USER_AGENT}, timeout=6)
        if resp.status_code == 200:
            rp.parse(resp.text.splitlines())
            allowed = rp.can_fetch(USER_AGENT, url) or rp.can_fetch("*", url)
            crawl_delay = rp.crawl_delay(USER_AGENT) or rp.crawl_delay("*")
            return bool(allowed), max(DEFAULT_MIN_DELAY_SEC, float(crawl_delay or DEFAULT_MIN_DELAY_SEC))
    except Exception:
        pass
    return True, DEFAULT_MIN_DELAY_SEC


def _enforce_rate_limit(domain: str, delay_sec: float) -> None:
    last = _DOMAIN_LAST_FETCH.get(domain)
    if last is not None:
        elapsed = time.time() - last
        if elapsed < delay_sec:
            time.sleep(delay_sec - elapsed)
    _DOMAIN_LAST_FETCH[domain] = time.time()


def _extract_published_date(soup: BeautifulSoup) -> Optional[str]:
    meta_selectors = [
        ("meta", {"property": "article:published_time"}),
        ("meta", {"name": "publication_date"}),
        ("meta", {"name": "date"}),
        ("meta", {"property": "og:updated_time"}),
    ]
    for tag, attrs in meta_selectors:
        el = soup.find(tag, attrs=attrs)
        if el and el.get("content"):
            return el["content"].strip()[:32]
    time_el = soup.find("time")
    if time_el:
        return (time_el.get("datetime") or time_el.get_text(strip=True))[:32]
    return None


def _extract_hydrated_js_text(soup: BeautifulSoup) -> str:
    """Extract structured text embedded by React/Next.js/Nuxt/JSON-LD on JS-heavy pages."""
    chunks: List[str] = []
    next_script = soup.find("script", id="__NEXT_DATA__")
    if next_script and next_script.string:
        try:
            data = json.loads(next_script.string)
            chunks.append(json.dumps(data)[:4000])
        except Exception:
            pass
    for ld in soup.find_all("script", type="application/ld+json"):
        if ld.string:
            chunks.append(ld.string.strip()[:2000])
    return " ".join(chunks)


def _try_playwright_render(url: str) -> Optional[str]:
    """Use Playwright headless browser when installed and static HTML appears JS-gated."""
    try:
        from playwright.sync_api import sync_playwright  # type: ignore

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent=USER_AGENT)
            page.goto(url, wait_until="networkidle", timeout=20000)
            html = page.content()
            browser.close()
            return html
    except Exception:
        return None


def scrape_esg_webpage(
    url: str,
    max_pages: int = 2,
    run_id: Optional[str] = None,
    exec_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Scrape one or more paginated ESG webpages while enforcing robots.txt, rate limiting,
    JS hydration/Playwright handling, and provenance timestamps.
    """
    parsed_url = urlparse(url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        return {"url": url, "status": "failed", "error": "Invalid webpage URL"}

    domain = parsed_url.netloc.lower()
    allowed, delay_sec = _check_robots_and_delay(url)
    retrieval_ts = datetime.now(timezone.utc).isoformat()

    if not allowed:
        record_llm_tool_call(
            run_id=run_id,
            exec_id=exec_id,
            agent_name="Web Scraping Agent",
            call_type="tool",
            provider="http_scraper",
            model_or_tool="robots_check",
            status="error",
            error=f"Disallowed by robots.txt for {url}",
        )
        return {
            "url": url,
            "domain": domain,
            "robots_allowed": False,
            "retrieval_timestamp": retrieval_ts,
            "status": "failed",
            "error": "Blocked by robots.txt policy",
        }

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; ESGIntelligenceBot/1.0)"
    }
    start = time.perf_counter()
    visited_urls: List[str] = []
    combined_texts: List[str] = []
    page_title = "Title not available"
    published_date = None
    fetch_method = "http"

    current_url: Optional[str] = url
    try:
        for page_idx in range(max_pages):
            if not current_url or current_url in visited_urls:
                break
            _enforce_rate_limit(domain, delay_sec)
            resp = requests.get(current_url, headers=headers, timeout=20)
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "").lower()
            if "html" not in ctype:
                if page_idx == 0:
                    return {
                        "url": url,
                        "domain": domain,
                        "robots_allowed": True,
                        "retrieval_timestamp": retrieval_ts,
                        "status": "failed",
                        "error": "URL does not return HTML",
                    }
                break

            visited_urls.append(current_url)
            html = resp.text
            soup = BeautifulSoup(html, "html.parser")

            if page_idx == 0:
                page_title = soup.title.get_text(strip=True) if soup.title else "Title not available"
                published_date = _extract_published_date(soup)

            js_data = _extract_hydrated_js_text(soup)

            for el in soup(["script", "style", "nav", "footer", "header", "aside"]):
                el.decompose()
            text = " ".join(soup.get_text(separator=" ", strip=True).split())

            # Detect JS-empty shell and attempt Playwright render if available
            if len(text) < 250 and page_idx == 0:
                rendered_html = _try_playwright_render(current_url)
                if rendered_html:
                    fetch_method = "playwright_js"
                    soup_js = BeautifulSoup(rendered_html, "html.parser")
                    for el in soup_js(["script", "style", "nav", "footer", "header", "aside"]):
                        el.decompose()
                    text = " ".join(soup_js.get_text(separator=" ", strip=True).split())
                elif js_data:
                    fetch_method = "hydrated_json"
                    text = f"{text} {js_data}".strip()

            combined_texts.append(text)

            # Follow rel="next" or explicit next-page link for pagination
            next_link = soup.find("a", rel=lambda v: v and "next" in v)
            if not next_link:
                next_link = soup.find("a", string=re.compile(r"^(Next|Next\s*Page|>|»)$", re.I))
            if next_link and next_link.get("href"):
                candidate_next = urljoin(current_url, next_link["href"])
                if urlparse(candidate_next).netloc.lower() == domain:
                    current_url = candidate_next
                else:
                    current_url = None
            else:
                current_url = None

        full_text = "\n\n".join(combined_texts)[:20000]
        content_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]
        latency_ms = (time.perf_counter() - start) * 1000.0

        record_llm_tool_call(
            run_id=run_id,
            exec_id=exec_id,
            agent_name="Web Scraping Agent",
            call_type="tool",
            provider=fetch_method,
            model_or_tool=domain,
            latency_ms=latency_ms,
            status="success",
        )
        return {
            "title": page_title,
            "url": url,
            "domain": domain,
            "visited_urls": visited_urls,
            "pages_scraped": len(visited_urls),
            "robots_allowed": True,
            "fetch_method": fetch_method,
            "published_date": published_date,
            "retrieval_timestamp": retrieval_ts,
            "content": full_text,
            "content_length": len(full_text),
            "content_hash": content_hash,
            "status": "completed",
        }
    except Exception as error:
        latency_ms = (time.perf_counter() - start) * 1000.0
        record_llm_tool_call(
            run_id=run_id,
            exec_id=exec_id,
            agent_name="Web Scraping Agent",
            call_type="tool",
            provider="http_scraper",
            model_or_tool=domain,
            latency_ms=latency_ms,
            status="error",
            error=str(error),
        )
        return {
            "url": url,
            "domain": domain,
            "robots_allowed": True,
            "retrieval_timestamp": retrieval_ts,
            "status": "failed",
            "error": str(error),
        }
