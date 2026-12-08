"""Web Search Agent using Tavily Search API with tool observability."""

import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from tavily import TavilyClient

from database.db import record_llm_tool_call

load_dotenv()


def search_esg_web(
    query: str,
    max_results: int = 5,
    run_id: Optional[str] = None,
    exec_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Search public ESG sources via Tavily and record latency/errors."""
    load_dotenv(override=False)
    api_key = os.getenv("TAVILY_API_KEY")
    start = time.perf_counter()

    if not api_key:
        record_llm_tool_call(
            run_id=run_id,
            exec_id=exec_id,
            agent_name="Web Search Agent",
            call_type="tool",
            provider="tavily",
            model_or_tool="tavily_search",
            status="error",
            error="TAVILY_API_KEY is missing from .env",
        )
        return {
            "query": query,
            "total_results": 0,
            "results": [],
            "status": "failed",
            "error": "TAVILY_API_KEY is missing from .env",
        }

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        now_iso = datetime.now(timezone.utc).isoformat()

        search_results = []
        for item in response.get("results", []):
            search_results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("content", ""),
                    "published_date": item.get("published_date"),
                    "retrieval_timestamp": now_iso,
                }
            )

        record_llm_tool_call(
            run_id=run_id,
            exec_id=exec_id,
            agent_name="Web Search Agent",
            call_type="tool",
            provider="tavily",
            model_or_tool="tavily_search",
            latency_ms=latency_ms,
            status="success",
        )
        return {
            "query": query,
            "total_results": len(search_results),
            "results": search_results,
            "retrieval_timestamp": now_iso,
            "status": "completed" if search_results else "no_results_found",
        }
    except Exception as error:
        latency_ms = (time.perf_counter() - start) * 1000.0
        record_llm_tool_call(
            run_id=run_id,
            exec_id=exec_id,
            agent_name="Web Search Agent",
            call_type="tool",
            provider="tavily",
            model_or_tool="tavily_search",
            latency_ms=latency_ms,
            status="error",
            error=str(error),
        )
        return {
            "query": query,
            "total_results": 0,
            "results": [],
            "status": "failed",
            "error": str(error),
        }
