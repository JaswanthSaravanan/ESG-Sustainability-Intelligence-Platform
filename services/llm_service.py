"""Provider-agnostic LLM gateway centered on Google Gemini with full token, latency, cost, and retry telemetry."""

import base64
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

from database.db import record_llm_tool_call

load_dotenv()

# Pricing per 1M tokens (USD) for cost observability
MODEL_PRICING_USD_PER_1M: Dict[str, Dict[str, float]] = {
    "gemini-3.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-3.5-flash-lite": {"input": 0.075, "output": 0.30},
    "gemini-3-flash-preview": {"input": 0.15, "output": 0.60},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}

FALLBACK_MODELS: List[str] = [
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
]


def get_gemini_api_key() -> Optional[str]:
    """Return configured Gemini API key from environment without caching stale values."""
    load_dotenv(override=False)
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def get_default_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash")


def is_llm_configured() -> bool:
    key = get_gemini_api_key()
    return bool(key and key.strip() and not key.startswith("your_"))


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING_USD_PER_1M.get(model, {"input": 0.15, "output": 0.60})
    return round(
        (input_tokens / 1_000_000.0) * pricing["input"]
        + (output_tokens / 1_000_000.0) * pricing["output"],
        6,
    )


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def call_gemini(
    prompt: str,
    agent_name: str,
    run_id: Optional[str] = None,
    exec_id: Optional[str] = None,
    system_instruction: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.1,
    response_mime_type: Optional[str] = None,
    max_retries: int = 1,
    timeout_seconds: float = 18.0,
    thinking_budget: int = 0,
    inline_images: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Invoke Google Gemini REST API with retries and persisted observability telemetry."""
    api_key = get_gemini_api_key()
    target_model = model or get_default_model()

    if not api_key or not api_key.strip() or api_key.startswith("your_"):
        record_llm_tool_call(
            run_id=run_id,
            exec_id=exec_id,
            agent_name=agent_name,
            call_type="llm",
            provider="google_gemini",
            model_or_tool=target_model,
            status="skipped_no_key",
            error="GEMINI_API_KEY not configured in .env",
        )
        return {
            "ok": False,
            "text": "",
            "error": "GEMINI_API_KEY not configured in .env",
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "latency_ms": 0.0,
            "cost_usd": 0.0,
            "retries": 0,
            "model": target_model,
        }

    parts: List[Dict[str, Any]] = [{"text": prompt}]
    for img in inline_images or []:
        parts.append(
            {
                "inline_data": {
                    "mime_type": img.get("mime_type", "image/png"),
                    "data": img["base64"],
                }
            }
        )

    payload: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": temperature,
            "thinkingConfig": {"thinkingBudget": thinking_budget},
        },
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    if response_mime_type:
        payload["generationConfig"]["responseMimeType"] = response_mime_type

    start = time.perf_counter()
    last_error = None
    attempts = 0
    candidate_models = [target_model] + [m for m in FALLBACK_MODELS if m != target_model]

    for attempt in range(max_retries + 1):
        attempts = attempt
        active_model = candidate_models[min(attempt, len(candidate_models) - 1)]
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{active_model}:generateContent?key={api_key}"
        )
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                resp = client.post(url, json=payload)
            if resp.status_code in (404, 429) or resp.status_code >= 500:
                last_error = f"{active_model} HTTP {resp.status_code}: {resp.text[:300]}"
                if attempt < max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                break
            resp.raise_for_status()
            target_model = active_model
            data = resp.json()
            candidates = data.get("candidates", [])
            text_parts = []
            if candidates:
                for p in candidates[0].get("content", {}).get("parts", []):
                    if "text" in p:
                        text_parts.append(p["text"])
            output_text = "\n".join(text_parts).strip()

            usage = data.get("usageMetadata", {})
            in_tok = int(usage.get("promptTokenCount", 0))
            out_tok = int(usage.get("candidatesTokenCount", 0))
            tot_tok = int(usage.get("totalTokenCount", in_tok + out_tok))
            latency_ms = (time.perf_counter() - start) * 1000.0
            cost_usd = estimate_cost_usd(target_model, in_tok, out_tok)

            record_llm_tool_call(
                run_id=run_id,
                exec_id=exec_id,
                agent_name=agent_name,
                call_type="llm",
                provider="google_gemini",
                model_or_tool=target_model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                retries=attempts,
                status="success",
            )
            return {
                "ok": True,
                "text": output_text,
                "error": None,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": tot_tok,
                "latency_ms": round(latency_ms, 2),
                "cost_usd": cost_usd,
                "retries": attempts,
                "model": target_model,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))

    latency_ms = (time.perf_counter() - start) * 1000.0
    record_llm_tool_call(
        run_id=run_id,
        exec_id=exec_id,
        agent_name=agent_name,
        call_type="llm",
        provider="google_gemini",
        model_or_tool=target_model,
        latency_ms=latency_ms,
        retries=attempts,
        status="error",
        error=last_error,
    )
    return {
        "ok": False,
        "text": "",
        "error": last_error,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "latency_ms": round(latency_ms, 2),
        "cost_usd": 0.0,
        "retries": attempts,
        "model": target_model,
    }


def call_gemini_json(
    prompt: str,
    agent_name: str,
    run_id: Optional[str] = None,
    exec_id: Optional[str] = None,
    system_instruction: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Call Gemini requesting structured JSON output and parse safely."""
    res = call_gemini(
        prompt=prompt,
        agent_name=agent_name,
        run_id=run_id,
        exec_id=exec_id,
        system_instruction=system_instruction,
        model=model,
        response_mime_type="application/json",
    )
    if not res["ok"]:
        return {**res, "data": None}
    try:
        parsed = json.loads(_strip_code_fences(res["text"]))
        return {**res, "data": parsed}
    except ValueError as exc:
        return {**res, "ok": False, "data": None, "error": f"Invalid JSON from LLM: {exc}"}


def ocr_image_bytes_with_gemini(
    image_bytes: bytes,
    agent_name: str = "Document Extraction Agent",
    run_id: Optional[str] = None,
    exec_id: Optional[str] = None,
    mime_type: str = "image/png",
) -> Dict[str, Any]:
    """Optional multimodal OCR fallback via Gemini Vision when local OCR yields sparse text."""
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return call_gemini(
        prompt=(
            "Transcribe all text, tables, headers, numbers, and units from this ESG document image accurately. "
            "Preserve table rows using '|' separators and do not invent or extrapolate missing values."
        ),
        agent_name=agent_name,
        run_id=run_id,
        exec_id=exec_id,
        inline_images=[{"mime_type": mime_type, "base64": encoded}],
    )
