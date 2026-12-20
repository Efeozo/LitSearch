"""
history.py - Lightweight JSON Persistence for LitSearch
=======================================================

Stores completed research runs in a local `.litsearch_history.json` file so
past reports survive browser refreshes and remain accessible offline.
"""

import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from agent import AgentState, CitationCheckResult, SourceItem, sanitize_web_title

HISTORY_FILE = Path(__file__).resolve().parent / ".litsearch_history.json"


def load_history() -> List[Dict[str, Any]]:
    """
    Loads saved research runs ordered newest-first.
    Returns an empty list if the history file does not exist or contains invalid JSON.
    """
    if not HISTORY_FILE.exists():
        return []

    try:
        raw = HISTORY_FILE.read_text(encoding="utf-8")
        data = json.loads(raw)
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        return []
    except (OSError, json.JSONDecodeError):
        return []


def _write_history(records: List[Dict[str, Any]]) -> None:
    """Writes the list of serialized run records to `HISTORY_FILE` as UTF-8 JSON."""
    HISTORY_FILE.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_run(state: AgentState, max_entries: int = 20) -> str:
    """
    Serializes an `AgentState` and upserts it at the front of the local history file.
    Returns the `run_id` assigned to the saved run.
    """
    if not state.run_id:
        state.run_id = uuid.uuid4().hex[:12]
    if not state.created_at:
        state.created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    record = asdict(state)
    existing = [r for r in load_history() if r.get("run_id") != state.run_id]
    updated = [record] + existing
    _write_history(updated[:max_entries])
    return state.run_id


def delete_run(run_id: str) -> None:
    """Removes a single saved run matching `run_id` from local history."""
    if not run_id:
        return
    records = [r for r in load_history() if r.get("run_id") != run_id]
    _write_history(records)


def clear_history() -> None:
    """Clears all saved runs from local history."""
    if HISTORY_FILE.exists():
        _write_history([])


def deserialize_state(record: Dict[str, Any]) -> AgentState:
    """
    Reconstructs an `AgentState` (with nested `SourceItem` and optional
    `CitationCheckResult`) from a JSON dictionary, tolerating missing keys.
    """
    raw_sources = record.get("sources") or []
    sources: List[SourceItem] = []
    for idx, src in enumerate(raw_sources, 1):
        if isinstance(src, dict):
            src_type = str(src.get("source_type", "Web (DuckDuckGo)"))
            raw_title = str(src.get("title", "Untitled"))
            clean_title = (
                sanitize_web_title(raw_title) if "Web" in src_type else raw_title
            )
            sources.append(
                SourceItem(
                    id=int(src.get("id", idx)),
                    title=clean_title,
                    url=str(src.get("url", "")),
                    snippet=str(src.get("snippet", "")),
                    source_type=src_type,
                    query_used=str(src.get("query_used", "")),
                    published=str(src.get("published", "N/A")),
                    authors=str(src.get("authors", "N/A")),
                )
            )

    raw_check = record.get("citation_check")
    citation_check = None
    if isinstance(raw_check, dict):
        citation_check = CitationCheckResult(
            cited_ids=list(raw_check.get("cited_ids", [])),
            invalid_ids=list(raw_check.get("invalid_ids", [])),
            uncited_ids=list(raw_check.get("uncited_ids", [])),
            verified_urls=list(raw_check.get("verified_urls", [])),
            unverified_urls=list(raw_check.get("unverified_urls", [])),
            all_valid=bool(raw_check.get("all_valid", False)),
        )

    raw_critic = record.get("claim_critic_result")
    claim_critic_result = raw_critic if isinstance(raw_critic, dict) else None

    return AgentState(
        topic=str(record.get("topic", "")),
        plan_reasoning=str(record.get("plan_reasoning", "")),
        initial_queries=list(record.get("initial_queries") or []),
        follow_up_query=record.get("follow_up_query"),
        reflection_critique=str(record.get("reflection_critique", "")),
        is_sufficient_initial=bool(record.get("is_sufficient_initial", True)),
        sources=sources,
        final_report=str(record.get("final_report", "")),
        queries_run_count=int(record.get("queries_run_count", 0)),
        reflection_steps_taken=int(record.get("reflection_steps_taken", 0)),
        reflection_skipped=bool(record.get("reflection_skipped", False)),
        warnings=list(record.get("warnings") or []),
        run_id=str(record.get("run_id", "")),
        created_at=str(record.get("created_at", "")),
        model_used=str(record.get("model_used", "")),
        hitl_edited=bool(record.get("hitl_edited", False)),
        synthesis_error=str(record.get("synthesis_error", "")),
        citation_check=citation_check,
        chat_history=list(record.get("chat_history") or []),
        literature_matrix=list(record.get("literature_matrix") or []),
        claim_critic_result=claim_critic_result,
    )
