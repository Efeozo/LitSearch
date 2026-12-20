"""
app.py - Minimalist Streamlit Frontend for LitSearch
====================================================

Provides a clean interface for the 4-stage research synthesis workflow:
  1. Planner (Structured query decomposition, with optional HITL review)
  2. Tool Execution (DuckDuckGo Web + ArXiv literature search)
  3. Reflection / Evaluator (Coverage verification and follow-up search)
  4. Synthesizer (Live-streamed Markdown report with verified citations & BibTeX)
"""

import csv
import html
import importlib
import io
import os
import re
import time
from typing import Any, Dict, List, Optional
import streamlit as st
from dotenv import load_dotenv

import agent as _agent_module

importlib.reload(_agent_module)

import history as _history_module

importlib.reload(_history_module)

from agent import (
    AgentState,
    ResearchAgent,
    clean_report_markdown,
    export_bibtex,
    export_report_pdf,
    extract_pdf_source,
    filter_cited_references,
    verify_citations,
)
from history import clear_history, deserialize_state, load_history, save_run

# Load environment variables from `.env`
load_dotenv(override=True)

# =====================================================================
# PAGE CONFIGURATION & MINIMAL CHROME
# =====================================================================
st.set_page_config(
    page_title="LitSearch",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Backup CSS to hide the Streamlit Deploy button cleanly
st.markdown(
    """
    <style>
    [data-testid="stAppDeployButton"] {
        display: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# SESSION STATE INITIALIZATION & CALLBACKS
# =====================================================================
if "agent_state" not in st.session_state:
    st.session_state["agent_state"] = None

if "pending_plan" not in st.session_state:
    st.session_state["pending_plan"] = None

if "topic_input" not in st.session_state:
    st.session_state["topic_input"] = ""

if "trigger_search" not in st.session_state:
    st.session_state["trigger_search"] = False

if "retry_synthesis_requested" not in st.session_state:
    st.session_state["retry_synthesis_requested"] = False

EXAMPLE_TOPICS = [
    (
        "RAG vs Long-Context LLMs",
        "Retrieval-Augmented Generation (RAG) vs Long-Context LLMs in academic research",
    ),
    (
        "Quantum Error Correction",
        "Quantum Error Correction codes and fault-tolerant superconducting qubits",
    ),
    (
        "CRISPR Off-Target Detection",
        "CRISPR-Cas9 off-target detection using deep learning models",
    ),
]


def _select_example(sample: str) -> None:
    """Callback when an example topic chip is clicked."""
    st.session_state["topic_input"] = sample
    st.session_state["pending_plan"] = None
    st.session_state["trigger_search"] = True


def _load_saved_run(record: Dict[str, Any]) -> None:
    """Callback to load a saved run from local history into the main view."""
    loaded = deserialize_state(record)
    st.session_state["agent_state"] = loaded
    st.session_state["pending_plan"] = None
    st.session_state["topic_input"] = loaded.topic
    st.session_state["trigger_search"] = False
    st.session_state["retry_synthesis_requested"] = False


def _reset_to_home() -> None:
    """Callback to clear the current view and start a fresh search."""
    st.session_state["agent_state"] = None
    st.session_state["pending_plan"] = None
    st.session_state["topic_input"] = ""
    st.session_state["trigger_search"] = False
    st.session_state["retry_synthesis_requested"] = False


def _clear_all_history() -> None:
    """Callback to wipe saved history from disk."""
    clear_history()


def _request_retry_synthesis() -> None:
    """Callback to trigger Step 4 retry without re-running Steps 1-3."""
    st.session_state["retry_synthesis_requested"] = True


def _build_wrapped_table_html(
    rows: List[Dict[str, Any]], col_widths: Optional[Dict[str, str]] = None
) -> str:
    """Builds a clean, multi-line wrapped HTML table with escaped cells."""
    if not rows:
        return ""
    columns = list(rows[0].keys())
    widths = col_widths or {}

    header_cells = "".join(
        f'<th style="text-align:left;padding:8px 10px;border-bottom:2px solid #cbd5e1;'
        f'background:#f8fafc;color:#0f172a;font-size:0.85rem;font-weight:600;'
        f'white-space:normal;word-wrap:break-word;'
        f'{("width:" + widths[col] + ";") if col in widths else ""}">'
        f"{html.escape(str(col))}</th>"
        for col in columns
    )

    body_rows: List[str] = []
    for row in rows:
        tds = "".join(
            f'<td style="text-align:left;padding:8px 10px;border-bottom:1px solid #e2e8f0;'
            f'color:#1e293b;font-size:0.86rem;line-height:1.45;vertical-align:top;'
            f'white-space:normal;word-wrap:break-word;overflow-wrap:anywhere;">'
            f"{html.escape(str(row.get(col, '')))}</td>"
            for col in columns
        )
        body_rows.append(f"<tr>{tds}</tr>")

    return (
        '<table style="width:100%;border-collapse:collapse;table-layout:fixed;margin:6px 0 10px 0;">'
        f"<thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


def _render_wrapped_table(
    rows: List[Dict[str, Any]], col_widths: Optional[Dict[str, str]] = None
) -> None:
    """Renders a multi-line wrapped HTML table inside Streamlit."""
    table_html = _build_wrapped_table_html(rows, col_widths=col_widths)
    if table_html:
        st.markdown(table_html, unsafe_allow_html=True)


def _matrix_to_csv(rows: List[Dict[str, Any]]) -> str:
    """Serializes structured table rows into CSV text for download."""
    if not rows:
        return ""
    buf = io.StringIO()
    fieldnames = list(rows[0].keys())
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


# =====================================================================
# SHARED PIPELINE RUNNER (STEPS 2-4)
# =====================================================================
def _inject_uploaded_pdfs(
    uploaded_files: List[Any],
    run_state: AgentState,
    status_box: Any = None,
) -> None:
    """
    Extracts selectable text from up to 2 uploaded local PDFs and injects them
    into `run_state.sources` as `Local PDF` entries before Step 2 runs.
    """
    if not uploaded_files:
        return

    capped_files = uploaded_files[:2]
    if len(uploaded_files) > 2:
        run_state.warnings.append("Only the first 2 uploaded PDFs were included.")

    if status_box is not None:
        st.divider()
        st.markdown("#### Uploaded Local PDFs")

    for pdf_file in capped_files:
        next_id = len(run_state.sources) + 1
        src, warn = extract_pdf_source(
            file_bytes=pdf_file.getvalue(),
            filename=pdf_file.name,
            source_id=next_id,
        )
        if warn:
            run_state.warnings.append(warn)
            if status_box is not None:
                st.caption(warn)
        elif src is not None:
            run_state.sources.append(src)
            if status_box is not None:
                st.caption(
                    f"Added [{src.id}] {src.title} ({len(src.snippet):,} chars extracted)."
                )


def _execute_steps_2_to_4(
    agent: ResearchAgent,
    run_state: AgentState,
    queries_to_run: List[str],
    max_web_results: int,
    max_arxiv_results: int,
    force_reflection_search: bool,
    status_box: Any,
) -> None:
    """
    Executes Step 2 (Web & ArXiv Retrieval), Step 3 (Reflection & optional follow-up),
    and Step 4 (Live-streamed Synthesis + Deterministic Citation Verification).
    """
    # ---------------------------------------------------------
    # STEP 2: TOOL EXECUTION (DuckDuckGo + ArXiv)
    # ---------------------------------------------------------
    status_box.update(label="Step 2/4: Searching ArXiv and Web...", state="running")
    st.divider()
    st.markdown("#### Step 2: Source Retrieval")

    for idx, q in enumerate(queries_to_run, 1):
        st.write(f"Executing query {idx}/{len(queries_to_run)}: `{q}`")
        new_sources, warnings = agent.execute_search_for_query(
            query=q,
            existing_sources=run_state.sources,
            max_web=max_web_results,
            max_arxiv=max_arxiv_results,
        )
        run_state.sources.extend(new_sources)
        run_state.warnings.extend(warnings)
        run_state.queries_run_count += 1
        st.caption(
            f"Retrieved {len(new_sources)} unique sources "
            f"({sum(1 for s in new_sources if 'Web' in s.source_type)} web, "
            f"{sum(1 for s in new_sources if 'ArXiv' in s.source_type)} ArXiv)."
        )

    # ---------------------------------------------------------
    # STEP 3: REFLECTION / EVALUATOR (GRACEFUL DEGRADATION)
    # ---------------------------------------------------------
    status_box.update(label="Step 3/4: Reflecting on results...", state="running")
    st.divider()
    st.markdown("#### Step 3: Coverage Evaluation")

    try:
        reflection = agent.reflect_on_sources(
            topic=run_state.topic,
            queries_run=queries_to_run,
            sources=run_state.sources,
        )
        run_state.reflection_steps_taken = 1
        run_state.reflection_critique = reflection.critique
        run_state.is_sufficient_initial = reflection.is_sufficient

        st.markdown(f"**Evaluation:** {reflection.critique}")

        should_follow_up = (not reflection.is_sufficient) or force_reflection_search
        follow_up_q = reflection.follow_up_query

        if should_follow_up and not follow_up_q:
            follow_up_q = f"{run_state.topic} recent benchmarks limitations"

        if should_follow_up and follow_up_q:
            run_state.follow_up_query = follow_up_q
            st.write(f"Running follow-up query: `{follow_up_q}`")
            extra_sources, extra_warnings = agent.execute_search_for_query(
                query=follow_up_q,
                existing_sources=run_state.sources,
                max_web=max_web_results,
                max_arxiv=max_arxiv_results,
            )
            run_state.sources.extend(extra_sources)
            run_state.warnings.extend(extra_warnings)
            run_state.queries_run_count += 1
            st.caption(f"Added {len(extra_sources)} additional sources from follow-up search.")
        else:
            st.caption("Initial source coverage is sufficient.")
    except Exception:
        run_state.reflection_steps_taken = 0
        run_state.reflection_skipped = True
        run_state.is_sufficient_initial = True
        run_state.reflection_critique = "Reflection skipped due to API overload"
        run_state.warnings.append(
            "Reflection skipped due to API overload. Proceeding directly to synthesis with retrieved sources."
        )
        st.caption(
            "Reflection skipped due to API overload; proceeding to synthesis with Step 2 sources."
        )

    # ---------------------------------------------------------
    # STEP 4: SYNTHESIZER (STREAMED LIVE BELOW STATUS BOX)
    # ---------------------------------------------------------
    status_box.update(label="Step 4/4: Writing final report...", state="running")
    st.divider()
    st.markdown("#### Step 4: Report Synthesis")
    st.write(f"Streaming synthesis across {len(run_state.sources)} sources...")


def _stream_and_finalize(
    agent: ResearchAgent,
    run_state: AgentState,
    status_box: Any,
) -> bool:
    """
    Streams the report onto the page with automatic recovery if a mid-stream 503
    interrupts generation, falls back to non-streaming across all candidate models
    on total stream failure, and preserves Step 2/3 state if Step 4 still fails.
    """
    report_placeholder = st.empty()
    final_text = ""
    last_error: Any = None

    for _ in range(len(agent.FALLBACK_MODELS)):
        try:
            with report_placeholder.container():
                stitched = st.write_stream(
                    agent.synthesize_report_stream(topic=run_state.topic, state=run_state)
                )
            final_text = stitched if isinstance(stitched, str) else "".join(stitched or [])
            if final_text.strip():
                break
        except Exception as stream_err:
            last_error = stream_err
            failed_model = agent.model_name
            next_model = agent.mark_model_failed(failed_model)
            report_placeholder.empty()
            if next_model:
                run_state.warnings.append(
                    f"Stream interrupted on {failed_model}; switched Step 4 to {next_model}."
                )
                status_box.update(
                    label=f"Step 4/4: Switching to {next_model} after stream interruption...",
                    state="running",
                )
                continue
            break

    try:
        if not final_text.strip():
            report_placeholder.empty()
            status_box.update(
                label="Step 4/4: Completing report via non-streaming fallback across all models...",
                state="running",
            )
            time.sleep(3.0)
            final_text = agent.synthesize_report(
                topic=run_state.topic,
                state=run_state,
                retry_delay=3.0,
            )

        cleaned_report = clean_report_markdown(final_text)
        run_state.final_report = filter_cited_references(cleaned_report, run_state.sources)
        run_state.model_used = agent.model_name
        run_state.synthesis_error = ""
        run_state.citation_check = verify_citations(run_state.final_report, run_state.sources)
        save_run(run_state)

        status_box.update(
            label=f"Completed: {len(run_state.sources)} sources analyzed across {run_state.queries_run_count} queries.",
            state="complete",
            expanded=False,
        )
        return True
    except Exception as synth_err:
        report_placeholder.empty()
        run_state.final_report = ""
        run_state.synthesis_error = str(synth_err or last_error or "Unknown synthesis error")
        status_box.update(
            label="Step 4 failed; retrieved sources and trace were preserved.",
            state="error",
            expanded=False,
        )
        return False


# =====================================================================
# SIDEBAR: SETTINGS & RECENT SEARCHES
# =====================================================================
with st.sidebar:
    st.header("Settings")

    raw_env_key = os.getenv("GEMINI_API_KEY", "").strip()
    env_api_key = "" if raw_env_key in ("", "your_gemini_api_key_here") else raw_env_key

    # Only show the API key input if the key is missing from .env
    if env_api_key:
        api_key_input = env_api_key
    else:
        api_key_input = st.text_input(
            "Gemini API Key",
            value="",
            type="password",
            placeholder="Paste API key or set in .env",
            help="Set GEMINI_API_KEY in the .env file to hide this prompt.",
        )

    model_name = st.selectbox(
        "Model",
        options=[
            "gemini-4-hydrogen",
            "gemini-3.5-flash-lite",
            "gemini-3-flash-preview",
            "gemini-3.8-flash",
            "gemini-3.6-flash",
        ],
        index=0,
    )

    max_web_results = st.slider(
        "Web results per query",
        min_value=1,
        max_value=5,
        value=3,
    )

    max_arxiv_results = st.slider(
        "ArXiv papers per query",
        min_value=1,
        max_value=5,
        value=2,
    )

    enable_hitl = st.checkbox(
        "Review queries before searching",
        value=False,
        help="Pause after query planning so you can edit, add, or remove search queries before retrieval.",
    )

    force_reflection_search = st.checkbox(
        "Force reflection follow-up search",
        value=False,
    )

    uploaded_pdfs = st.file_uploader(
        "Upload PDFs (optional, max 2)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload 1-2 local PDFs to synthesize alongside ArXiv and web results.",
    )
    if uploaded_pdfs:
        ready_names = ", ".join(f.name for f in uploaded_pdfs[:2])
        st.caption(f"Ready for next search: {ready_names}")
        if len(uploaded_pdfs) > 2:
            st.caption("Only the first 2 PDFs will be processed.")

    st.divider()
    st.caption("Recent Searches")

    if st.session_state["agent_state"] is not None or st.session_state["pending_plan"] is not None:
        st.button(
            "New search",
            key="new_search_btn",
            on_click=_reset_to_home,
            use_container_width=True,
        )

    saved_runs = load_history()
    if not saved_runs:
        st.caption("No saved runs yet.")
    else:
        for idx, rec in enumerate(saved_runs[:10]):
            topic_text = str(rec.get("topic", "Untitled")).strip()
            short_topic = (topic_text[:44] + "...") if len(topic_text) > 47 else topic_text
            src_count = len(rec.get("sources") or [])
            run_id = rec.get("run_id", str(idx))
            st.button(
                f"{short_topic} ({src_count})",
                key=f"history_{run_id}_{idx}",
                on_click=_load_saved_run,
                args=(rec,),
                use_container_width=True,
            )

        st.button(
            "Clear history",
            key="clear_history_btn",
            on_click=_clear_all_history,
            type="secondary",
            use_container_width=True,
        )


# =====================================================================
# HEADER & TOP SEARCH BAR (ENTER-TO-SEARCH BORDERLESS FORM)
# =====================================================================
st.title("LitSearch")
st.caption("Literature & Web Synthesis Agent")

with st.form("search_form", border=False):
    col_input, col_btn = st.columns([4, 1], vertical_alignment="bottom")
    with col_input:
        topic_query = st.text_input(
            "Research Topic",
            key="topic_input",
            placeholder="Enter a research topic or question...",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Search", type="secondary", use_container_width=True)


# =====================================================================
# TRIGGER SEARCH (FORM SUBMIT OR EXAMPLE CHIP)
# =====================================================================
empty_state_slot = st.empty()
is_running = False
should_start_search = submitted or st.session_state.pop("trigger_search", False)

if should_start_search:
    active_topic = (topic_query or st.session_state.get("topic_input", "")).strip()
    if not api_key_input or api_key_input.strip() == "your_gemini_api_key_here":
        st.error("Please provide a valid Google Gemini API Key in the .env file or sidebar.")
    elif not active_topic:
        st.warning("Please enter a research topic to investigate.")
    else:
        is_running = True
        empty_state_slot.empty()
        try:
            agent = ResearchAgent(api_key=api_key_input, model_name=model_name)

            if enable_hitl:
                # Pause after Step 1 so the user can review and edit planned queries
                with st.status("Step 1/4: Planning search queries...", expanded=True) as status_box:
                    st.markdown("#### Step 1: Query Planning")
                    plan = agent.plan_research(active_topic)
                    st.markdown(f"**Reasoning:** {plan.reasoning}")
                    for idx, q in enumerate(plan.queries, 1):
                        st.markdown(f"- Query {idx}: `{q}`")
                    status_box.update(
                        label="Step 1 complete: Review planned queries below.",
                        state="complete",
                        expanded=False,
                    )

                st.session_state["pending_plan"] = {
                    "topic": active_topic,
                    "reasoning": plan.reasoning,
                    "queries": list(plan.queries),
                    "model_name": agent.model_name,
                    "failed_models": list(agent.failed_models),
                }
                st.session_state["agent_state"] = None
                st.rerun()
            else:
                # Full automatic 4-step pipeline with live streaming report
                st.session_state["pending_plan"] = None
                run_state = AgentState(topic=active_topic)

                status_box = st.status("Running literature and web search...", expanded=True)
                with status_box:
                    status_box.update(label="Step 1/4: Planning search queries...", state="running")
                    st.markdown("#### Step 1: Query Planning")
                    plan = agent.plan_research(run_state.topic)
                    run_state.plan_reasoning = plan.reasoning
                    run_state.initial_queries = plan.queries

                    st.markdown(f"**Reasoning:** {plan.reasoning}")
                    for idx, q in enumerate(plan.queries, 1):
                        st.markdown(f"- Query {idx}: `{q}`")

                    _inject_uploaded_pdfs(uploaded_pdfs, run_state, status_box=status_box)

                    _execute_steps_2_to_4(
                        agent=agent,
                        run_state=run_state,
                        queries_to_run=run_state.initial_queries,
                        max_web_results=max_web_results,
                        max_arxiv_results=max_arxiv_results,
                        force_reflection_search=force_reflection_search,
                        status_box=status_box,
                    )

                # Save Step 2/3 state before Step 4 so retrieved sources are never lost
                st.session_state["agent_state"] = run_state
                _stream_and_finalize(agent=agent, run_state=run_state, status_box=status_box)
                st.session_state["agent_state"] = run_state
                st.rerun()

        except Exception as err:
            st.error(f"Execution error: {err}")


# =====================================================================
# HUMAN-IN-THE-LOOP (HITL) QUERY APPROVAL PANEL
# =====================================================================
if st.session_state["pending_plan"] is not None:
    pending = st.session_state["pending_plan"]
    st.subheader("Review Planned Queries")
    st.caption(f"Planner reasoning: {pending['reasoning']}")

    with st.form("hitl_approval_form"):
        edited_queries: List[str] = []
        for idx, q in enumerate(pending["queries"]):
            val = st.text_input(
                f"Query {idx + 1}",
                value=q,
                key=f"hitl_q_{idx}",
            )
            edited_queries.append(val)

        extra_query = st.text_input(
            "Additional query (optional)",
            value="",
            placeholder="Add another search query or leave blank...",
            key="hitl_q_extra",
        )

        col_run, col_cancel, _ = st.columns([1, 1, 3])
        with col_run:
            approve_clicked = st.form_submit_button(
                "Run Search", type="primary", use_container_width=True
            )
        with col_cancel:
            cancel_clicked = st.form_submit_button(
                "Cancel", type="secondary", use_container_width=True
            )

    if cancel_clicked:
        st.session_state["pending_plan"] = None
        st.rerun()

    if approve_clicked:
        final_queries = [q.strip() for q in edited_queries if q.strip()]
        if extra_query.strip():
            final_queries.append(extra_query.strip())

        if not final_queries:
            st.warning("Keep at least one query to run the search.")
        else:
            is_running = True
            empty_state_slot.empty()
            try:
                agent = ResearchAgent(
                    api_key=api_key_input,
                    model_name=pending.get("model_name", model_name),
                    failed_models=pending.get("failed_models"),
                )
                run_state = AgentState(
                    topic=pending["topic"],
                    plan_reasoning=pending["reasoning"],
                    initial_queries=final_queries,
                    hitl_edited=(final_queries != pending["queries"]),
                )
                st.session_state["pending_plan"] = None

                status_box = st.status("Running approved search queries...", expanded=True)
                with status_box:
                    st.markdown("#### Step 1: Approved Queries")
                    for idx, q in enumerate(final_queries, 1):
                        st.markdown(f"- Query {idx}: `{q}`")

                    _inject_uploaded_pdfs(uploaded_pdfs, run_state, status_box=status_box)

                    _execute_steps_2_to_4(
                        agent=agent,
                        run_state=run_state,
                        queries_to_run=final_queries,
                        max_web_results=max_web_results,
                        max_arxiv_results=max_arxiv_results,
                        force_reflection_search=force_reflection_search,
                        status_box=status_box,
                    )

                # Save Step 2/3 state before Step 4 so retrieved sources are never lost
                st.session_state["agent_state"] = run_state
                _stream_and_finalize(agent=agent, run_state=run_state, status_box=status_box)
                st.session_state["agent_state"] = run_state
                st.rerun()

            except Exception as err:
                st.error(f"Execution error: {err}")


# =====================================================================
# RETRY STEP 4 SYNTHESIS ONLY (PRESERVING STEPS 1-3)
# =====================================================================
if st.session_state.pop("retry_synthesis_requested", False) and st.session_state["agent_state"] is not None:
    if not api_key_input or api_key_input.strip() == "your_gemini_api_key_here":
        st.error("Please provide a valid Google Gemini API Key in the .env file or sidebar.")
    else:
        is_running = True
        empty_state_slot.empty()
        retry_state: AgentState = st.session_state["agent_state"]
        retry_state.synthesis_error = ""
        try:
            agent = ResearchAgent(api_key=api_key_input, model_name=model_name)
            status_box = st.status("Retrying Step 4/4: Writing final report...", expanded=True)
            with status_box:
                st.markdown("#### Step 4: Report Synthesis")
                st.write(
                    f"Reusing {len(retry_state.sources)} retrieved sources from Steps 2-3..."
                )
            _stream_and_finalize(agent=agent, run_state=retry_state, status_box=status_box)
            st.session_state["agent_state"] = retry_state
            st.rerun()
        except Exception as err:
            retry_state.synthesis_error = str(err)
            st.session_state["agent_state"] = retry_state
            st.rerun()


# =====================================================================
# LANDING EMPTY STATE (EXAMPLE CHIPS)
# =====================================================================
if (
    st.session_state["agent_state"] is None
    and st.session_state["pending_plan"] is None
    and not is_running
):
    with empty_state_slot.container():
        st.caption("Example topics")
        chip_cols = st.columns(len(EXAMPLE_TOPICS))
        for idx, (short_label, full_question) in enumerate(EXAMPLE_TOPICS):
            with chip_cols[idx]:
                st.button(
                    short_label,
                    key=f"example_chip_{idx}",
                    on_click=_select_example,
                    args=(full_question,),
                    help=full_question,
                    use_container_width=True,
                )

        st.caption(
            "Workflow: query planning -> DuckDuckGo & ArXiv retrieval -> coverage reflection -> cited synthesis"
        )


# =====================================================================
# DISPLAY RESULTS: RUN SUMMARY & TABS
# =====================================================================
if (
    st.session_state["agent_state"] is not None
    and st.session_state["pending_plan"] is None
    and not is_running
):
    active_state: AgentState = st.session_state["agent_state"]

    web_count = sum(1 for s in active_state.sources if "Web" in s.source_type)
    arxiv_count = sum(1 for s in active_state.sources if "ArXiv" in s.source_type)
    pdf_count = sum(1 for s in active_state.sources if "Local PDF" in s.source_type)
    source_parts = [f"{web_count} web", f"{arxiv_count} ArXiv"]
    if pdf_count > 0:
        source_parts.append(f"{pdf_count} PDF")
    source_breakdown = ", ".join(source_parts)

    word_count = len(active_state.final_report.split()) if active_state.final_report else 0
    if active_state.reflection_skipped:
        reflection_note = "reflection skipped"
    elif active_state.reflection_steps_taken == 1:
        reflection_note = "1 reflection pass"
    else:
        reflection_note = f"{active_state.reflection_steps_taken} reflection passes"

    citation_note = ""
    check = active_state.citation_check
    if check is not None:
        total_sources = len(active_state.sources)
        cited_count = len(check.cited_ids)
        if check.all_valid:
            citation_note = f" · {cited_count}/{total_sources} sources cited (verified)"
        else:
            issue_count = len(check.invalid_ids) + len(check.unverified_urls)
            citation_note = f" · {cited_count}/{total_sources} sources cited ({issue_count} flagged)"

    st.caption(
        f"Run summary: {active_state.queries_run_count} queries executed · "
        f"{len(active_state.sources)} sources analyzed ({source_breakdown}) · "
        f"{reflection_note} · "
        f"{word_count:,} words{citation_note}"
    )

    if active_state.synthesis_error:
        st.error(f"Step 4 synthesis failed: {active_state.synthesis_error}")
        col_retry, _ = st.columns([1, 4])
        with col_retry:
            st.button(
                "Retry Synthesis",
                key="retry_synthesis_btn",
                on_click=_request_retry_synthesis,
                type="primary",
                use_container_width=True,
            )

    if active_state.warnings:
        with st.expander("Search Notices", expanded=False):
            for w in active_state.warnings:
                st.warning(w)

    tab_report, tab_sources, tab_trace, tab_ask = st.tabs(
        [
            "Report",
            f"Sources ({len(active_state.sources)})",
            "Agent Trace",
            "Ask Sources",
        ]
    )

    # -----------------------------------------------------------------
    # TAB 1: REPORT + MARKDOWN & BIBTEX EXPORTS
    # -----------------------------------------------------------------
    with tab_report:
        safe_filename = re.sub(r"[^a-zA-Z0-9_-]+", "_", active_state.topic.lower())[:50].strip("_")
        base_name = safe_filename or "topic"
        bibtex_data = export_bibtex(active_state.sources)

        if active_state.final_report:
            pdf_bytes = export_report_pdf(
                active_state.final_report, topic=active_state.topic
            )
            col_spacer, col_md, col_pdf, col_bib = st.columns([2, 1, 1, 1])
            with col_md:
                st.download_button(
                    label="Download Markdown",
                    data=active_state.final_report,
                    file_name=f"report_{base_name}.md",
                    mime="text/markdown",
                    type="secondary",
                    use_container_width=True,
                )
            with col_pdf:
                st.download_button(
                    label="Download PDF",
                    data=pdf_bytes,
                    file_name=f"report_{base_name}.pdf",
                    mime="application/pdf",
                    type="secondary",
                    use_container_width=True,
                )
            with col_bib:
                st.download_button(
                    label="Download BibTeX",
                    data=bibtex_data,
                    file_name=f"references_{base_name}.bib",
                    mime="application/x-bibtex",
                    type="secondary",
                    use_container_width=True,
                )

            st.markdown(active_state.final_report)
        else:
            if active_state.sources:
                col_spacer, col_bib = st.columns([4, 1])
                with col_bib:
                    st.download_button(
                        label="Download BibTeX",
                        data=bibtex_data,
                        file_name=f"references_{base_name}.bib",
                        mime="application/x-bibtex",
                        type="secondary",
                        use_container_width=True,
                    )
            st.info(
                "Report synthesis did not complete. Click Retry Synthesis above to run Step 4 using the retrieved sources."
            )

    # -----------------------------------------------------------------
    # TAB 2: SOURCES INSPECTOR & ON-DEMAND LITERATURE MATRIX
    # -----------------------------------------------------------------
    with tab_sources:
        if not active_state.sources:
            st.info("No external sources were retrieved.")
        else:
            col_mat_btn, col_mat_info = st.columns([1.4, 3.6], vertical_alignment="center")
            with col_mat_btn:
                matrix_clicked = st.button(
                    "Generate Literature Matrix",
                    key="generate_matrix_btn",
                    type="secondary",
                    use_container_width=True,
                )
            with col_mat_info:
                st.caption("Extracts a structured comparison table (Title, Year, Method, Key Finding) on demand.")

            if matrix_clicked:
                if not api_key_input or api_key_input.strip() == "your_gemini_api_key_here":
                    st.error("Please provide a valid Google Gemini API Key in the .env file or sidebar.")
                else:
                    try:
                        with st.spinner("Extracting structured literature matrix..."):
                            matrix_agent = ResearchAgent(api_key=api_key_input, model_name=model_name)
                            active_state.literature_matrix = matrix_agent.generate_literature_matrix(
                                topic=active_state.topic,
                                sources=active_state.sources,
                            )
                            st.session_state["agent_state"] = active_state
                            if active_state.final_report:
                                save_run(active_state)
                        st.rerun()
                    except Exception as mat_err:
                        st.error(f"Could not generate literature matrix: {mat_err}")

            if active_state.literature_matrix:
                _render_wrapped_table(
                    active_state.literature_matrix,
                    col_widths={
                        "ID": "7%",
                        "Title": "25%",
                        "Year": "8%",
                        "Method": "25%",
                        "Key Finding": "35%",
                    },
                )
                csv_safe_name = (
                    re.sub(r"[^a-zA-Z0-9_-]+", "_", active_state.topic.lower())[:50].strip("_")
                    or "topic"
                )
                col_csv_spacer, col_csv_btn = st.columns([4, 1])
                with col_csv_btn:
                    st.download_button(
                        label="Download CSV",
                        data=_matrix_to_csv(active_state.literature_matrix),
                        file_name=f"literature_matrix_{csv_safe_name}.csv",
                        mime="text/csv",
                        type="secondary",
                        use_container_width=True,
                    )
                st.divider()

            for src in active_state.sources:
                if "ArXiv" in src.source_type:
                    badge = "ArXiv"
                elif "Local PDF" in src.source_type:
                    badge = "PDF"
                else:
                    badge = "Web"

                with st.expander(f"[{src.id}] ({badge}) {src.title}", expanded=False):
                    if src.url.startswith(("http://", "https://")):
                        st.markdown(f"- **URL:** [{src.url}]({src.url})")
                    else:
                        st.markdown(f"- **Source:** {src.source_type} ({src.url})")
                    st.markdown(f"- **Type:** {src.source_type}")
                    st.markdown(f"- **Query:** `{src.query_used}`")
                    if src.authors != "N/A":
                        st.markdown(f"- **Authors:** {src.authors} ({src.published})")
                    st.markdown("**Excerpt:**")
                    if len(src.snippet) > 1200:
                        st.write(src.snippet[:1200] + "...")
                        st.caption(f"Showing first 1,200 of {len(src.snippet):,} extracted characters.")
                    else:
                        st.write(src.snippet)

    # -----------------------------------------------------------------
    # TAB 3: AGENT TRACE & ON-DEMAND CLAIM CRITIC
    # -----------------------------------------------------------------
    with tab_trace:
        st.markdown("#### Step 1: Planner Output")
        st.json(
            {
                "topic": active_state.topic,
                "reasoning": active_state.plan_reasoning,
                "initial_queries": active_state.initial_queries,
                "hitl_edited": active_state.hitl_edited,
            }
        )

        st.markdown("#### Step 2: Tool Execution")
        st.write(
            f"Executed {active_state.queries_run_count} total queries across DuckDuckGo and ArXiv."
        )

        st.markdown("#### Step 3: Reflection Output")
        st.json(
            {
                "status": (
                    "Reflection skipped due to API overload"
                    if active_state.reflection_skipped
                    else "Completed"
                ),
                "is_sufficient_initial": active_state.is_sufficient_initial,
                "critique": active_state.reflection_critique,
                "follow_up_query_executed": active_state.follow_up_query,
            }
        )

        st.markdown("#### Step 4: Citation Verification")
        if active_state.citation_check is not None:
            chk = active_state.citation_check
            st.json(
                {
                    "model_used": active_state.model_used or model_name,
                    "all_valid": chk.all_valid,
                    "cited_source_ids": chk.cited_ids,
                    "invalid_citation_ids": chk.invalid_ids,
                    "uncited_source_ids": chk.uncited_ids,
                    "verified_urls_count": len(chk.verified_urls),
                    "unverified_urls": chk.unverified_urls,
                }
            )
        else:
            st.caption("Citation verification metadata is unavailable for this run.")

        st.divider()
        st.markdown("#### On-Demand Claim Critic")
        col_critic_btn, col_critic_info = st.columns([1.2, 3.8], vertical_alignment="center")
        with col_critic_btn:
            critic_clicked = st.button(
                "Run Claim Critic",
                key="run_claim_critic_btn",
                type="secondary",
                disabled=not (active_state.final_report and active_state.sources),
                use_container_width=True,
            )
        with col_critic_info:
            st.caption("Audits key report claims against the raw retrieved source snippets.")

        if critic_clicked:
            if not api_key_input or api_key_input.strip() == "your_gemini_api_key_here":
                st.error("Please provide a valid Google Gemini API Key in the .env file or sidebar.")
            else:
                try:
                    with st.spinner("Auditing report claims against source excerpts..."):
                        critic_agent = ResearchAgent(api_key=api_key_input, model_name=model_name)
                        active_state.claim_critic_result = critic_agent.run_claim_critic(
                            report=active_state.final_report,
                            sources=active_state.sources,
                        )
                        st.session_state["agent_state"] = active_state
                        if active_state.final_report:
                            save_run(active_state)
                    st.rerun()
                except Exception as critic_err:
                    st.error(f"Could not run Claim Critic: {critic_err}")

        if active_state.claim_critic_result:
            critic = active_state.claim_critic_result
            st.caption(
                f"Audit summary: {critic.get('supported_count', 0)}/{critic.get('total_claims', 0)} "
                f"claims supported · {critic.get('weakly_supported_count', 0)} weakly supported"
            )
            if critic.get("summary"):
                st.write(critic["summary"])
            if critic.get("claims"):
                _render_wrapped_table(
                    critic["claims"],
                    col_widths={
                        "Claim": "32%",
                        "Citations": "10%",
                        "Status": "14%",
                        "Note": "44%",
                    },
                )

    # -----------------------------------------------------------------
    # TAB 4: ASK SOURCES (FOLLOW-UP Q&A WITH DYNAMIC SEARCH)
    # -----------------------------------------------------------------
    with tab_ask:
        if not active_state.sources:
            st.info("Retrieve sources first to ask follow-up questions.")
        else:
            st.caption(
                "Ask follow-up questions grounded in the retrieved sources. If needed, the agent will automatically run a targeted search."
            )

            for msg in active_state.chat_history:
                role = msg.get("role", "user")
                with st.chat_message(role):
                    if role == "assistant" and msg.get("search_query"):
                        added = msg.get("added_sources", 0)
                        st.caption(
                            f"Dynamic search: `{msg['search_query']}` (added {added} sources)"
                        )
                    st.markdown(msg.get("content", ""))

            followup_q = st.chat_input(
                "Ask a follow-up question about these sources...",
                key="followup_chat_input",
            )

            if followup_q and followup_q.strip():
                if not api_key_input or api_key_input.strip() == "your_gemini_api_key_here":
                    st.error("Please provide a valid Google Gemini API Key in the .env file or sidebar.")
                else:
                    clean_q = followup_q.strip()
                    with st.chat_message("user"):
                        st.markdown(clean_q)

                    try:
                        chat_agent = ResearchAgent(api_key=api_key_input, model_name=model_name)
                        search_query_used = None
                        added_count = 0

                        with st.spinner("Evaluating whether additional sources are needed..."):
                            try:
                                route = chat_agent.route_followup_question(
                                    topic=active_state.topic,
                                    question=clean_q,
                                    sources=active_state.sources,
                                    report=active_state.final_report,
                                )
                            except Exception:
                                route = None

                        if route and route.needs_search and route.search_query:
                            search_query_used = route.search_query.strip()
                            with st.spinner(f"Searching ArXiv and Web for `{search_query_used}`..."):
                                new_sources, extra_warns = chat_agent.execute_search_for_query(
                                    query=search_query_used,
                                    existing_sources=active_state.sources,
                                    max_web=max_web_results,
                                    max_arxiv=max_arxiv_results,
                                )
                                active_state.sources.extend(new_sources)
                                active_state.warnings.extend(extra_warns)
                                active_state.queries_run_count += 1
                                added_count = len(new_sources)

                        with st.spinner("Synthesizing answer from verified sources..."):
                            answer_text = chat_agent.answer_followup_question(
                                topic=active_state.topic,
                                question=clean_q,
                                sources=active_state.sources,
                                chat_history=active_state.chat_history,
                                report=active_state.final_report,
                            )

                        active_state.chat_history.append({"role": "user", "content": clean_q})
                        active_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": answer_text,
                                "search_query": search_query_used,
                                "added_sources": added_count,
                            }
                        )
                        st.session_state["agent_state"] = active_state
                        if active_state.final_report:
                            save_run(active_state)
                        st.rerun()
                    except Exception as chat_err:
                        st.error(f"Follow-up Q&A failed: {chat_err}")
