"""ESG Research Agent: separates primary document findings from secondary web context and identifies disclosure gaps."""

import re
from typing import Any, Dict, List, Optional

from services.llm_service import call_gemini, is_llm_configured


def research_esg_information(
    mapped_records: List[Dict[str, Any]],
    web_research: Optional[Dict[str, Any]] = None,
    run_id: Optional[str] = None,
    exec_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyze mapped ESG indicators against primary evidence and secondary web research."""
    findings: List[Dict[str, Any]] = []
    research_gaps: List[Dict[str, Any]] = []
    web_findings: List[Dict[str, Any]] = []

    web_content = ""
    web_title = ""
    web_url = ""
    web_status = "not_available"
    retrieval_ts = None

    if web_research:
        web_content = web_research.get("content", "")
        web_title = web_research.get("title", "")
        web_url = web_research.get("url", "")
        web_status = web_research.get("status", "unknown")
        retrieval_ts = web_research.get("retrieval_timestamp")

    sentences = re.split(r"(?<=[.!?])\s+", web_content)
    stop_words = {
        "the", "is", "are", "was", "were", "and", "or", "of", "in", "for", "to",
        "a", "an", "with", "from", "by", "consumption", "report", "reported",
    }

    def get_words(text: Any) -> set:
        return {
            w.lower()
            for w in re.findall(r"\b[a-zA-Z0-9]+\b", str(text or ""))
            if w.lower() not in stop_words
        }

    for record in mapped_records:
        keyword = record.get("keyword", "")
        indicator = record.get("indicator_name")
        category = record.get("category")
        value = record.get("value")
        evidence = record.get("evidence")
        unit = record.get("unit")

        if not evidence:
            research_gaps.append({"indicator": keyword, "reason": "Supporting evidence missing from uploaded document"})
        if not unit:
            research_gaps.append({"indicator": keyword, "reason": "Measurement unit missing"})

        findings.append(
            {
                "indicator": indicator,
                "category": category,
                "value": value,
                "unit": unit,
                "evidence": evidence,
                "source": record.get("page_or_cell_ref") or "Uploaded ESG document",
                "source_type": "primary",
                "research_status": "evidence_available" if evidence else "evidence_missing",
            }
        )

        if web_content and web_status == "completed":
            search_words = get_words(f"{keyword} {indicator or ''} {category or ''}")
            matching_sentences = []
            for sentence in sentences:
                matched = search_words.intersection(get_words(sentence))
                if len(matched) >= 2:
                    matching_sentences.append(
                        {"text": sentence.strip(), "matched_terms": sorted(matched), "match_score": len(matched)}
                    )
            matching_sentences.sort(key=lambda item: item["match_score"], reverse=True)
            best_matches = matching_sentences[:2]
            web_findings.append(
                {
                    "indicator": indicator,
                    "keyword": keyword,
                    "web_context_found": bool(best_matches),
                    "relevant_excerpts": [item["text"] for item in best_matches],
                    "matched_terms": [item["matched_terms"] for item in best_matches],
                    "source_title": web_title,
                    "source_url": web_url,
                    "retrieval_timestamp": retrieval_ts,
                    "source_type": "secondary",
                    "verification_status": "secondary_context_only",
                    "note": "External webpage is secondary context; it does not override primary corporate disclosures.",
                }
            )

    llm_synthesis = None
    if is_llm_configured() and findings:
        facts_brief = [
            f"{f['indicator']}: {f['value']} {f['unit']} ({f['source']})"
            for f in findings[:25]
        ]
        res = call_gemini(
            prompt=(
                "Provide a concise 3-bullet ESG research synthesis summarizing primary disclosures and gaps "
                "using ONLY these verified findings (cite source refs verbatim):\n"
                + "\n".join(facts_brief)
                + f"\nGaps count: {len(research_gaps)}; Secondary web URL: {web_url or 'None'}"
            ),
            agent_name="Research Agent",
            run_id=run_id,
            exec_id=exec_id,
        )
        if res.get("ok"):
            llm_synthesis = res["text"]

    web_research_summary = {
        "status": web_status,
        "source_title": web_title,
        "source_url": web_url,
        "retrieval_timestamp": retrieval_ts,
        "content_length": len(web_content),
        "indicators_with_web_context": sum(1 for item in web_findings if item["web_context_found"]),
        "web_findings": web_findings,
    }

    return {
        "total_indicators_reviewed": len(mapped_records),
        "total_findings": len(findings),
        "research_gaps_count": len(research_gaps),
        "findings": findings,
        "research_gaps": research_gaps,
        "web_research": web_research_summary,
        "llm_synthesis": llm_synthesis,
        "status": "completed",
    }
