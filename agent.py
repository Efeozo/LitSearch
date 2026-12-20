"""
agent.py - Modular Agentic Research Assistant Core Logic
========================================================

This file implements a transparent, 4-step Agentic Workflow designed to be easy
to understand and explain for a university project:

1. PLANNER: Takes a research topic and uses Gemini (with Structured Outputs) to
   break it down into 3 distinct search queries.
2. TOOL EXECUTION: Queries both the live web (via DuckDuckGo) and academic
   literature (via ArXiv) without requiring paid search API keys.
3. REFLECTION (Evaluator): Reviews the gathered sources against the original
   topic to identify any knowledge gaps. If a key angle is missing, it generates
   a targeted follow-up query and triggers an extra search round.
4. SYNTHESIZER: Compiles all verified sources into a structured academic
   Markdown report complete with inline citations and a numbered References list.
"""

import io
import re
import time
import unicodedata
from typing import List, Dict, Any, Optional, Iterator
from urllib.parse import urlparse
from dataclasses import dataclass, field
from pydantic import BaseModel, Field

# Google GenAI SDK (new official library: `google-genai`)
from google import genai
from google.genai import types

# Free search tools & PDF reader
try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS
import arxiv

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from fpdf import FPDF
except ImportError:
    FPDF = None


# =====================================================================
# 1. DATA STRUCTURES & PYDANTIC SCHEMAS (Structured LLM Outputs)
# =====================================================================

class ResearchPlanSchema(BaseModel):
    """Schema enforced on Step 1 (Planner) so Gemini returns clean JSON."""
    reasoning: str = Field(
        description="Brief explanation of why these 3 angles were chosen to cover the topic."
    )
    queries: List[str] = Field(
        description="Exactly 3 specific, distinct search queries to investigate the topic."
    )


class ReflectionSchema(BaseModel):
    """Schema enforced on Step 3 (Reflection/Evaluator) to check coverage."""
    is_sufficient: bool = Field(
        description="True if the gathered sources thoroughly cover the topic; False if an important angle is missing."
    )
    critique: str = Field(
        description="Detailed evaluation of what the current sources cover well and what gaps (if any) remain."
    )
    follow_up_query: Optional[str] = Field(
        default=None,
        description="If is_sufficient is False, provide 1 targeted search query to fill the missing gap. Otherwise null/empty."
    )


class FollowUpRouterSchema(BaseModel):
    """Schema enforced on follow-up Q&A routing to decide whether extra search is needed."""
    needs_search: bool = Field(
        description="True if answering the follow-up question accurately requires fetching new external sources."
    )
    reasoning: str = Field(
        description="Brief explanation of why existing sources suffice or what extra angle is needed."
    )
    search_query: Optional[str] = Field(
        default=None,
        description="Targeted 4-8 word search query if needs_search is True; otherwise null."
    )


class LiteratureMatrixRow(BaseModel):
    """Single row in the structured literature comparison table."""
    source_id: int = Field(description="Numeric source ID [n].")
    title: str = Field(description="Concise paper or source title.")
    year: str = Field(description="Publication year or 'N/A'.")
    method: str = Field(description="Core methodology, model, or approach used.")
    key_finding: str = Field(description="Primary empirical or conceptual takeaway.")


class LiteratureMatrixSchema(BaseModel):
    """Schema enforced on the on-demand Literature Matrix extractor."""
    rows: List[LiteratureMatrixRow] = Field(
        description="Structured comparison rows for the academic and PDF sources."
    )


class ClaimAuditItem(BaseModel):
    """Audit result for a single factual claim in the generated report."""
    claim: str = Field(description="Concise paraphrase or quote of the claim audited.")
    cited_ids: List[int] = Field(description="Numeric source IDs cited for this claim.")
    status: str = Field(description="Either 'supported' or 'weakly_supported'.")
    note: str = Field(description="Short justification comparing the claim against the cited source excerpts.")


class ClaimCriticSchema(BaseModel):
    """Schema enforced on the on-demand Claim Critic verification pass."""
    summary: str = Field(description="Brief overall assessment of claim grounding across the report.")
    claims: List[ClaimAuditItem] = Field(description="6 to 10 audited factual claims from the report.")


@dataclass
class SourceItem:
    """Represents a single piece of evidence retrieved from Web or ArXiv."""
    id: int
    title: str
    url: str
    snippet: str
    source_type: str  # "Web (DuckDuckGo)" or "Academic (ArXiv)"
    query_used: str
    published: str = "N/A"
    authors: str = "N/A"


@dataclass
class CitationCheckResult:
    """Deterministic verification summary comparing report citations against retrieved sources."""
    cited_ids: List[int] = field(default_factory=list)
    invalid_ids: List[int] = field(default_factory=list)
    uncited_ids: List[int] = field(default_factory=list)
    verified_urls: List[str] = field(default_factory=list)
    unverified_urls: List[str] = field(default_factory=list)
    all_valid: bool = True


@dataclass
class AgentState:
    """Tracks the complete state and metrics of a research run for the UI."""
    topic: str
    plan_reasoning: str = ""
    initial_queries: List[str] = field(default_factory=list)
    follow_up_query: Optional[str] = None
    reflection_critique: str = ""
    is_sufficient_initial: bool = True
    sources: List[SourceItem] = field(default_factory=list)
    final_report: str = ""
    queries_run_count: int = 0
    reflection_steps_taken: int = 0
    reflection_skipped: bool = False
    warnings: List[str] = field(default_factory=list)
    run_id: str = ""
    created_at: str = ""
    model_used: str = ""
    hitl_edited: bool = False
    synthesis_error: str = ""
    citation_check: Optional[CitationCheckResult] = None
    chat_history: List[Dict[str, Any]] = field(default_factory=list)
    literature_matrix: List[Dict[str, str]] = field(default_factory=list)
    claim_critic_result: Optional[Dict[str, Any]] = None


# =====================================================================
# 2. AGENT CLASS IMPLEMENTATION
# =====================================================================

class ResearchAgent:
    """
    An explicit, step-by-step Agentic Research Assistant powered by Google Gemini.
    """

    FALLBACK_MODELS = [
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-flash-lite-latest",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
    ]

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-4-hydrogen",
        failed_models: Optional[List[str]] = None,
    ):
        """
        Initialize the Google GenAI client with a 30s request timeout and
        SDK-level retries disabled so fallback stays fast.
        """
        if not api_key or not api_key.strip():
            raise ValueError("A valid Google Gemini API Key is required.")
        self.client = genai.Client(
            api_key=api_key.strip(),
            http_options=types.HttpOptions(
                timeout=30_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self.model_name = model_name
        self.failed_models: set[str] = set(failed_models or [])

    def _ordered_candidates(self) -> List[str]:
        """Returns deduplicated candidate models with healthy models ordered before failed ones."""
        unique = list(dict.fromkeys([self.model_name] + self.FALLBACK_MODELS))
        healthy = [m for m in unique if m not in self.failed_models]
        failed = [m for m in unique if m in self.failed_models]
        return healthy + failed

    def mark_model_failed(self, failed_model: str) -> Optional[str]:
        """
        Records `failed_model` as unavailable for the current run and advances
        `self.model_name` to the next healthy fallback model if one exists.
        """
        if failed_model:
            self.failed_models.add(failed_model)
        for candidate in self.FALLBACK_MODELS:
            if candidate not in self.failed_models:
                self.model_name = candidate
                return candidate
        return None

    def _call_gemini(
        self,
        prompt: str,
        config: types.GenerateContentConfig,
        stream: bool = False,
        retry_delay: float = 2.0,
    ):
        """
        Shared helper for all Gemini calls (Steps 1, 3, and 4).
        On 503/429/timeout/500, retries once after `retry_delay` seconds and then falls back
        immediately to the next model in `FALLBACK_MODELS`. On 404, skips immediately.
        Keeps fallback sticky across steps by updating `self.model_name` and `self.failed_models`.
        """
        candidate_models = self._ordered_candidates()
        last_error = None

        for candidate in candidate_models:
            for attempt in range(2):
                try:
                    if not stream:
                        response = self.client.models.generate_content(
                            model=candidate,
                            contents=prompt,
                            config=config,
                        )
                        self.model_name = candidate
                        self.failed_models.discard(candidate)
                        return response

                    stream_iter = iter(
                        self.client.models.generate_content_stream(
                            model=candidate,
                            contents=prompt,
                            config=config,
                        )
                    )
                    # Pull the first non-empty chunk eagerly so stream startup errors
                    # (503/429/timeout/404) are caught before returning the generator.
                    first_text = None
                    for chunk in stream_iter:
                        text = getattr(chunk, "text", None)
                        if text:
                            first_text = text
                            break

                    self.model_name = candidate
                    self.failed_models.discard(candidate)

                    def _chunk_generator(first=first_text, rest=stream_iter) -> Iterator[str]:
                        if first:
                            yield first
                        for chunk in rest:
                            text = getattr(chunk, "text", None)
                            if text:
                                yield text

                    return _chunk_generator()

                except Exception as e:
                    last_error = e
                    err_lower = str(e).lower()

                    if any(
                        token in err_lower
                        for token in ("404", "not_found", "429", "resource_exhausted")
                    ):
                        self.failed_models.add(candidate)
                        break

                    is_transient = any(
                        token in err_lower
                        for token in (
                            "503",
                            "unavailable",
                            "500",
                            "internal",
                            "504",
                            "deadline_exceeded",
                            "timeout",
                            "timed out",
                        )
                    )
                    if is_transient:
                        if attempt == 0:
                            time.sleep(retry_delay)
                            continue
                        self.failed_models.add(candidate)
                        break

                    raise

        raise last_error

    # -----------------------------------------------------------------
    # STEP 1: PLANNER
    # -----------------------------------------------------------------
    def plan_research(self, topic: str) -> ResearchPlanSchema:
        """
        Step 1: Analyzes the user's research topic and generates 3 targeted search queries.
        Uses Gemini's Structured Outputs (`response_schema`) to guarantee valid JSON.
        """
        prompt = f"""
        You are an expert academic research planner.
        The user wants to research the following topic:
        "{topic}"

        Break this topic down into 3 distinct, complementary search queries that will work well
        on both web search engines and academic paper repositories (like ArXiv).
        - Query 1 should focus on core concepts, definitions, or foundational state-of-the-art.
        - Query 2 should focus on technical methodologies, architectures, or empirical findings.
        - Query 3 should focus on real-world applications, challenges, limitations, or future directions.

        Keep each query concise (4 to 8 keywords) and avoid overly complex boolean operators.
        """

        response = self._call_gemini(
            prompt=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ResearchPlanSchema,
                temperature=0.3,
            ),
            stream=False,
        )

        # Parse the structured JSON response into our Pydantic model
        plan: ResearchPlanSchema = response.parsed
        # Ensure we always cap at 3 queries even if the model returns more
        plan.queries = plan.queries[:3]
        return plan

    # -----------------------------------------------------------------
    # STEP 2: TOOL EXECUTION (DuckDuckGo Web Search & ArXiv Papers)
    # -----------------------------------------------------------------
    def search_web_ddg(
        self, query: str, max_results: int = 3, start_id: int = 1
    ) -> tuple[List[SourceItem], Optional[str]]:
        """
        Tool 2A: Searches the live web using `duckduckgo-search` (DDGS) with strict
        SafeSearch enabled and deterministic adult/spam filtering.
        Returns a tuple of (list_of_sources, optional_warning_message).
        """
        results: List[SourceItem] = []
        warning: Optional[str] = None

        try:
            with DDGS() as ddgs:
                ddg_gen = ddgs.text(
                    query,
                    region="us-en",
                    safesearch="on",
                    max_results=max_results + 3,
                )
                if ddg_gen:
                    for item in ddg_gen:
                        if len(results) >= max_results:
                            break
                        title = sanitize_web_title(item.get("title", "Untitled Web Page"))
                        url = item.get("href", item.get("url", ""))
                        body = item.get("body", "No snippet available.")
                        if not is_safe_web_result(title, url, body) or not is_relevant_web_result(
                            query, title, url, body
                        ):
                            continue
                        results.append(
                            SourceItem(
                                id=start_id + len(results),
                                title=title,
                                url=url,
                                snippet=body,
                                source_type="Web (DuckDuckGo)",
                                query_used=query,
                            )
                        )
        except Exception as e:
            warning = f"DuckDuckGo search warning for '{query}': {str(e)}"

        return results, warning

    def search_arxiv_papers(
        self, query: str, max_results: int = 2, start_id: int = 1
    ) -> tuple[List[SourceItem], Optional[str]]:
        """
        Tool 2B: Searches academic preprints on ArXiv using the `arxiv` library.
        Returns a tuple of (list_of_sources, optional_warning_message).
        """
        results: List[SourceItem] = []
        warning: Optional[str] = None

        try:
            client = arxiv.Client(page_size=max_results, delay_seconds=1.0, num_retries=2)
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )

            for idx, paper in enumerate(client.results(search)):
                authors_list = [a.name for a in paper.authors[:4]]
                if len(paper.authors) > 4:
                    authors_list.append("et al.")
                authors_str = ", ".join(authors_list) if authors_list else "Unknown Authors"

                published_str = (
                    paper.published.strftime("%Y-%m-%d") if paper.published else "N/A"
                )
                # Clean newlines in abstract summary
                abstract_snippet = " ".join(paper.summary.split())
                if len(abstract_snippet) > 650:
                    abstract_snippet = abstract_snippet[:650] + "..."

                results.append(
                    SourceItem(
                        id=start_id + idx,
                        title=paper.title,
                        url=paper.entry_id,
                        snippet=abstract_snippet,
                        source_type="Academic (ArXiv)",
                        query_used=query,
                        published=published_str,
                        authors=authors_str,
                    )
                )
        except Exception as e:
            warning = f"ArXiv search warning for '{query}': {str(e)}"

        return results, warning

    def execute_search_for_query(
        self,
        query: str,
        existing_sources: List[SourceItem],
        max_web: int = 3,
        max_arxiv: int = 2,
    ) -> tuple[List[SourceItem], List[str]]:
        """
        Runs both DuckDuckGo and ArXiv searches for a single query, deduplicating by URL
        and assigning sequential citation IDs.
        """
        new_sources: List[SourceItem] = []
        warnings: List[str] = []
        seen_urls = {s.url for s in existing_sources if s.url}

        next_id = len(existing_sources) + 1

        # 1. Search Web via DuckDuckGo
        web_items, web_warn = self.search_web_ddg(
            query, max_results=max_web, start_id=next_id
        )
        if web_warn:
            warnings.append(web_warn)

        for item in web_items:
            if item.url and item.url not in seen_urls:
                item.id = next_id
                next_id += 1
                seen_urls.add(item.url)
                new_sources.append(item)

        # Small polite pause between network requests
        time.sleep(0.3)

        # 2. Search ArXiv for academic papers
        arxiv_items, arxiv_warn = self.search_arxiv_papers(
            query, max_results=max_arxiv, start_id=next_id
        )
        if arxiv_warn:
            warnings.append(arxiv_warn)

        for item in arxiv_items:
            if item.url and item.url not in seen_urls:
                item.id = next_id
                next_id += 1
                seen_urls.add(item.url)
                new_sources.append(item)

        return new_sources, warnings

    # -----------------------------------------------------------------
    # STEP 3: REFLECTION / EVALUATOR
    # -----------------------------------------------------------------
    def reflect_on_sources(
        self, topic: str, queries_run: List[str], sources: List[SourceItem]
    ) -> ReflectionSchema:
        """
        Step 3: Evaluates whether the gathered sources provide comprehensive coverage
        of the user's topic. If an angle is missing, generates 1 follow-up query.
        """
        sources_summary = self._format_sources_for_prompt(sources)

        prompt = f"""
        You are a critical academic research evaluator performing a reflection step.

        Original Research Topic: "{topic}"
        Queries Executed So Far: {queries_run}

        Gathered Sources ({len(sources)} total):
        {sources_summary}

        Task:
        Evaluate whether these sources provide sufficient depth, breadth, and evidence to write
        a well-rounded academic report on "{topic}".
        - If an important perspective, recent development, empirical benchmark, or counter-argument
          is missing or underrepresented, set `is_sufficient` to False and provide 1 specific
          `follow_up_query` to fill that gap.
        - If the sources already cover theoretical background, methodology, and practical impact
          adequately, set `is_sufficient` to True.
        """

        response = self._call_gemini(
            prompt=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ReflectionSchema,
                temperature=0.2,
            ),
            stream=False,
        )

        return response.parsed

    # -----------------------------------------------------------------
    # STEP 4: SYNTHESIZER
    # -----------------------------------------------------------------
    def _build_synthesis_prompt(self, topic: str, state: AgentState) -> str:
        """Builds the grounded academic report synthesis prompt shared by blocking and streaming modes."""
        sources_context = self._format_sources_for_prompt(state.sources)

        return f"""
        You are a senior academic researcher writing a comprehensive, well-structured research report.

        Research Topic: "{topic}"

        Below are the verified sources gathered by our research agent from the Web, ArXiv, and any uploaded Local PDFs.
        Each source has a unique bracketed number like [1], [2], etc.

        === VERIFIED SOURCES ===
        {sources_context}
        ========================

        Write a detailed, publication-quality academic research report in Markdown format.
        Follow this exact structure:

        ## <Generate a Proper, Capitalized Academic Title for the Report>

        ### Executive Summary
        Provide a high-level synthesis of the topic, core problem statement, and main takeaways (1-2 paragraphs).

        ### Key Findings & Core Themes
        Organize the body into 3 to 4 logical thematic subsections using standard level-3 Markdown headings (`### <Thematic Subheading>`).
        - Synthesize insights across both academic papers (ArXiv) and web sources.
        - Use inline numeric citations like [1], [2, 5] throughout every paragraph to attribute claims to the provided sources.
        - Highlight technical methodologies, empirical evidence, and real-world applications.

        ### Challenges, Limitations & Future Directions
        Discuss open research questions, technical bottlenecks, ethical considerations, or industry trends supported by the sources.

        ### Conclusion
        A concise closing summary tying the findings together.

        ### References
        List ONLY the sources that you actually cited inline with `[n]` in the sections above (never list uncited sources).
        Keep each source's exact original ID number `[n]` and clickable Markdown link using the exact URL provided (for Local PDFs, list the title without inventing an HTTP link):
        Example format:
        - **[1]** [Title of Source](https://exact-url-from-source) — *Source Type* (Authors / Date if available)

        CRITICAL RULES:
        - Do NOT repeat the user's raw lowercase prompt as an H1 (`#`) title. Always generate a formal, properly capitalized academic title as an H2 (`##`) heading at the very top.
        - Use ONLY `##` for the main title and `###` for sections and subsections. Never use `####`, never wrap headings in `**bold**`, never escape `#` with a backslash, and never indent headings with leading spaces.
        - Do NOT use any emojis anywhere in the report.
        - NEVER invent or hallucinate URLs. Only use the exact URLs provided in the VERIFIED SOURCES list above.
        - If no sources were retrieved due to network restrictions, state that clearly and provide a foundational overview clearly marked as general model knowledge.
        """

    def synthesize_report(
        self, topic: str, state: AgentState, retry_delay: float = 2.0
    ) -> str:
        """
        Step 4: Synthesizes all gathered Web and ArXiv sources into a polished,
        structured academic research report in Markdown with real inline citations.
        """
        prompt = self._build_synthesis_prompt(topic, state)

        response = self._call_gemini(
            prompt=prompt,
            config=types.GenerateContentConfig(
                temperature=0.4,
            ),
            stream=False,
            retry_delay=retry_delay,
        )

        cleaned = clean_report_markdown(response.text or "Error: Model returned an empty report.")
        return filter_cited_references(cleaned, state.sources)

    def synthesize_report_stream(self, topic: str, state: AgentState) -> Iterator[str]:
        """
        Step 4 (Streaming): Yields the synthesized Markdown report incrementally
        so the UI can display tokens live via `st.write_stream`.
        """
        prompt = self._build_synthesis_prompt(topic, state)
        yield from self._call_gemini(
            prompt=prompt,
            config=types.GenerateContentConfig(
                temperature=0.4,
            ),
            stream=True,
        )

    # -----------------------------------------------------------------
    # PHASE 2: FOLLOW-UP Q&A ROUTER, LITERATURE MATRIX & CLAIM CRITIC
    # -----------------------------------------------------------------
    def route_followup_question(
        self,
        topic: str,
        question: str,
        sources: List[SourceItem],
        report: str = "",
    ) -> FollowUpRouterSchema:
        """
        Determines whether a follow-up user question can be answered directly from
        the retrieved sources/report or requires a targeted live search.
        """
        sources_summary = self._format_sources_for_prompt(sources)
        report_excerpt = (report or "")[:2000]

        prompt = f"""
        You are an intelligent query router for an academic research assistant.

        Research Topic: "{topic}"
        User Follow-Up Question: "{question}"

        Existing Sources ({len(sources)} total):
        {sources_summary}

        Report Excerpt:
        {report_excerpt}

        Decide whether answering "{question}" thoroughly requires fetching NEW external sources
        via DuckDuckGo and ArXiv:
        - Set `needs_search` to False if the question asks to compare, summarize, clarify, or
          analyze the existing sources (e.g., "Compare [2] and [5]" or "Summarize key takeaways").
        - Set `needs_search` to True and provide 1 concise 4-8 keyword `search_query` if the
          question asks about an angle, metric, method, or subtopic not adequately covered
          in the existing sources.
        """

        response = self._call_gemini(
            prompt=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=FollowUpRouterSchema,
                temperature=0.1,
            ),
            stream=False,
        )
        return response.parsed

    def answer_followup_question(
        self,
        topic: str,
        question: str,
        sources: List[SourceItem],
        chat_history: List[Dict[str, Any]],
        report: str = "",
    ) -> str:
        """
        Answers a follow-up question strictly grounded in the retrieved `sources`
        and recent `chat_history`, using inline `[n]` citations.
        """
        sources_context = self._format_sources_for_prompt(sources)
        recent_turns = chat_history[-6:] if chat_history else []
        history_block = "\n".join(
            f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}"
            for m in recent_turns
        )

        prompt = f"""
        You are a rigorous academic research assistant answering a follow-up question.

        Original Research Topic: "{topic}"

        === VERIFIED SOURCES ===
        {sources_context}
        ========================

        Recent Conversation:
        {history_block or "None"}

        Current User Question: "{question}"

        Instructions:
        - Answer clearly, concisely, and directly using ONLY evidence from the VERIFIED SOURCES above.
        - Cite claims inline with bracketed numbers like [1] or [2, 4].
        - If the sources do not contain enough evidence for part of the question, state that clearly.
        - Do NOT invent URLs or citation numbers, and do NOT use any emojis.
        """

        response = self._call_gemini(
            prompt=prompt,
            config=types.GenerateContentConfig(temperature=0.3),
            stream=False,
        )
        return clean_report_markdown(response.text or "Unable to generate a response.")

    def generate_literature_matrix(
        self, topic: str, sources: List[SourceItem]
    ) -> List[Dict[str, str]]:
        """
        On-demand tool: extracts a structured comparison table (Title, Year, Method, Key Finding)
        from the academic ArXiv and Local PDF sources (falling back to all sources if none).
        """
        if not sources:
            return []

        academic_sources = [
            s for s in sources if ("ArXiv" in s.source_type or "Local PDF" in s.source_type)
        ]
        target_sources = (academic_sources or sources)[:15]
        sources_context = self._format_sources_for_prompt(target_sources)

        prompt = f"""
        You are extracting a structured Literature Comparison Matrix for the topic: "{topic}".

        Sources:
        {sources_context}

        For each source listed above, extract one clean row with:
        - `source_id`: exact numeric ID [n]
        - `title`: clean title
        - `year`: 4-digit publication year (or "Local" / "N/A" if unavailable)
        - `method`: concise summary (5-12 words) of the methodology, model, or framework
        - `key_finding`: concise summary (8-18 words) of the primary finding or contribution

        Base every field strictly on the source excerpt provided. Do not use emojis.
        """

        response = self._call_gemini(
            prompt=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=LiteratureMatrixSchema,
                temperature=0.1,
            ),
            stream=False,
        )
        parsed: LiteratureMatrixSchema = response.parsed
        return [
            {
                "ID": f"[{row.source_id}]",
                "Title": row.title,
                "Year": row.year,
                "Method": row.method,
                "Key Finding": row.key_finding,
            }
            for row in (parsed.rows if parsed else [])
        ]

    def run_claim_critic(
        self, report: str, sources: List[SourceItem]
    ) -> Dict[str, Any]:
        """
        On-demand Critic Agent: audits key factual claims in the report body against
        the raw retrieved source excerpts to identify supported vs. weakly supported claims.
        """
        if not report or not sources:
            return {
                "summary": "No report or sources available to audit.",
                "supported_count": 0,
                "weakly_supported_count": 0,
                "total_claims": 0,
                "claims": [],
            }

        body, _ = _split_report_body_and_refs(report)
        sources_context = self._format_sources_for_prompt(sources)

        prompt = f"""
        You are a strict academic Claim Critic auditing a synthesized research report.

        === REPORT BODY ===
        {body[:9000]}
        ===================

        === RAW RETRIEVED SOURCES ===
        {sources_context}
        =============================

        Task:
        Select 6 to 10 specific factual or technical claims from the REPORT BODY and verify
        each one against the exact RAW RETRIEVED SOURCES cited for it.
        For each claim:
        - `claim`: concise statement of the claim from the report
        - `cited_ids`: list of integer IDs cited for that claim
        - `status`: "supported" if directly backed by the cited source excerpts, or
          "weakly_supported" if extrapolated, vague, or missing direct backing in the excerpts
        - `note`: 1-sentence justification referencing the cited excerpt(s)

        Do not use emojis.
        """

        response = self._call_gemini(
            prompt=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ClaimCriticSchema,
                temperature=0.1,
            ),
            stream=False,
        )
        parsed: ClaimCriticSchema = response.parsed
        claims_list = parsed.claims if parsed else []

        normalized_claims = []
        supported_count = 0
        weak_count = 0
        for item in claims_list:
            status_val = (
                "supported"
                if (item.status or "").strip().lower() == "supported"
                else "weakly_supported"
            )
            if status_val == "supported":
                supported_count += 1
            else:
                weak_count += 1
            normalized_claims.append(
                {
                    "Claim": item.claim,
                    "Citations": ", ".join(f"[{cid}]" for cid in item.cited_ids) or "None",
                    "Status": "Supported" if status_val == "supported" else "Weakly supported",
                    "Note": item.note,
                }
            )

        return {
            "summary": parsed.summary if parsed else "",
            "supported_count": supported_count,
            "weakly_supported_count": weak_count,
            "total_claims": len(normalized_claims),
            "claims": normalized_claims,
        }

    # -----------------------------------------------------------------
    # HELPER METHODS
    # -----------------------------------------------------------------
    def _format_sources_for_prompt(self, sources: List[SourceItem]) -> str:
        """Formats the list of SourceItem objects into a clean text block for LLM prompts."""
        if not sources:
            return "No external sources were retrieved."

        blocks = []
        for s in sources:
            meta = f"Type: {s.source_type} | Query: '{s.query_used}'"
            if s.authors != "N/A":
                meta += f" | Authors: {s.authors} ({s.published})"
            blocks.append(
                f"[{s.id}] Title: {s.title}\n"
                f"    URL: {s.url}\n"
                f"    {meta}\n"
                f"    Excerpt: {s.snippet}\n"
            )
        return "\n".join(blocks)


# =====================================================================
# 3. TITLE SANITIZER, PDF EXTRACTOR, SAFETY FILTER, VERIFICATION & BIBTEX
# =====================================================================

def sanitize_web_title(title: str, max_len: int = 120) -> str:
    """
    Cleans DuckDuckGo web result titles by stripping concatenated `...` segments
    (keeping the first clean segment) and capping length at `max_len` characters.
    """
    cleaned = " ".join((title or "").split())
    if not cleaned:
        return "Untitled Web Page"

    segments = [seg.strip(" |:-") for seg in re.split(r"\.{3,}|\u2026", cleaned)]
    non_empty = [seg for seg in segments if seg]
    if len(non_empty) > 1 and len(non_empty[0]) >= 12:
        cleaned = non_empty[0]

    if len(cleaned) > max_len:
        truncated = cleaned[: max_len - 3].rsplit(" ", 1)[0].strip(" |:-,;")
        if len(truncated) < 20:
            truncated = cleaned[: max_len - 3].strip()
        cleaned = f"{truncated}..."

    return cleaned


def extract_pdf_source(
    file_bytes: bytes,
    filename: str,
    source_id: int,
    max_chars: int = 8000,
) -> tuple[Optional[SourceItem], Optional[str]]:
    """
    Extracts selectable text from an uploaded PDF using `pypdf` and caps it to a
    balanced head+tail slice (~5,500 start chars + ~2,500 end chars, trimming trailing
    References when possible). Returns `(None, warning)` for scanned/image-only PDFs.
    """
    if PdfReader is None:
        return None, f"Skipped '{filename}': pypdf is not installed."

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text: List[str] = []
        for page in reader.pages:
            page_txt = (page.extract_text() or "").strip()
            if page_txt:
                pages_text.append(page_txt)

        full_text = "\n\n".join(pages_text).strip()
        if len(full_text) < 40:
            return (
                None,
                f"Skipped '{filename}': no selectable text layer detected (scanned or image-only PDF).",
            )

        # Trim trailing References / Bibliography section if it appears in the second half
        ref_match = None
        for match in re.finditer(r"(?im)^\s*(?:references|bibliography)\s*$", full_text):
            if match.start() >= len(full_text) * 0.5 and match.start() >= 1500:
                ref_match = match
        if ref_match is not None:
            full_text = full_text[: ref_match.start()].rstrip()

        # Normalize excessive whitespace per line while keeping paragraph breaks
        full_text = re.sub(r"[ \t]+", " ", full_text)
        full_text = re.sub(r"\n{3,}", "\n\n", full_text).strip()

        if len(full_text) > max_chars:
            head_len = min(5500, int(max_chars * 0.6875))
            tail_len = max_chars - head_len
            excerpt = (
                full_text[:head_len].rstrip()
                + "\n\n[... middle section omitted ...]\n\n"
                + full_text[-tail_len:].lstrip()
            )
        else:
            excerpt = full_text

        meta = reader.metadata
        raw_meta_title = str(getattr(meta, "title", "") or "").strip() if meta else ""
        raw_meta_author = str(getattr(meta, "author", "") or "").strip() if meta else ""

        fallback_title = re.sub(r"\.pdf$", "", filename, flags=re.IGNORECASE).replace("_", " ").strip()
        title = (
            raw_meta_title
            if (raw_meta_title and len(raw_meta_title) >= 4 and "untitled" not in raw_meta_title.lower())
            else (fallback_title or filename)
        )
        authors = raw_meta_author if raw_meta_author else "Uploaded Document"

        return (
            SourceItem(
                id=source_id,
                title=sanitize_web_title(title, max_len=140),
                url=f"local://{filename}",
                snippet=excerpt,
                source_type="Local PDF",
                query_used="Uploaded PDF",
                published="Local",
                authors=authors,
            ),
            None,
        )
    except Exception as e:
        return None, f"Skipped '{filename}': failed to read PDF ({str(e)})."


BLOCKED_DOMAIN_TOKENS = (
    "pornhub",
    "xvideos",
    "xnxx",
    "xhamster",
    "redtube",
    "youporn",
    "spankbang",
    "tube8",
    "chaturbate",
    "onlyfans",
    "brazzers",
    "shemaletube",
    "tgtube",
    "trannytube",
    "sexvideos",
    "porntube",
    "sextube",
    "cam4",
    "stripchat",
    "livejasmin",
    "bongacams",
    "erome",
    "motherless",
    "eporner",
    "tnaflix",
    "drtuber",
    "txxx",
    "hclips",
    "upornia",
    "beeg",
    "fapello",
    "rule34",
    "nhentai",
    "hentai",
    "xxx",
    "adult",
    "escort",
    "camgirl",
)

NSFW_SUBSTRINGS = (
    "porn",
    "shemale",
    "tranny",
    "transexual",
    "transsexual",
    "hentai",
    "xvideos",
    "xnxx",
    "xhamster",
    "redtube",
    "youporn",
    "chaturbate",
    "stripchat",
    "onlyfans",
    "brazzers",
    "tgtube",
    "porntube",
    "sextube",
    "sex video",
    "sex videos",
    "adult video",
    "adult videos",
    "camgirl",
    "blowjob",
    "handjob",
    "dildo",
    "erotic",
    "fetish",
    "nude video",
)

NSFW_WORD_REGEX = re.compile(r"\b(xxx|nsfw|milf|escort|escorts|camsex)\b")


def is_safe_web_result(title: str, url: str, snippet: str) -> bool:
    """
    Deterministic safety filter that drops SEO-poisoned adult/NSFW or spam
    DuckDuckGo results before they enter the research pipeline.
    """
    cleaned_url = (url or "").strip()
    if not (cleaned_url.startswith("http://") or cleaned_url.startswith("https://")):
        return False

    hostname = urlparse(cleaned_url).netloc.lower()
    if not hostname:
        return False

    if any(token in hostname for token in BLOCKED_DOMAIN_TOKENS):
        return False

    combined = f"{title or ''} {cleaned_url} {snippet or ''}".lower()
    if any(term in combined for term in NSFW_SUBSTRINGS):
        return False

    if NSFW_WORD_REGEX.search(combined):
        return False

    return True


QUERY_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "using",
    "into",
    "over",
    "between",
    "about",
    "that",
    "this",
    "how",
    "what",
    "why",
    "are",
    "was",
    "were",
    "role",
    "study",
    "research",
    "analysis",
    "review",
    "paper",
    "papers",
    "recent",
    "new",
}


def is_relevant_web_result(query: str, title: str, url: str, snippet: str) -> bool:
    """
    Lightweight relevance check that rejects off-topic web search results
    containing none of the meaningful query terms (or their 5-char stems).
    """
    raw_tokens = re.findall(r"[a-z0-9]{3,}", (query or "").lower())
    tokens = [t for t in raw_tokens if t not in QUERY_STOPWORDS]
    if not tokens:
        return True

    combined = f"{title or ''} {url or ''} {snippet or ''}".lower()
    for token in tokens:
        stem = token[:5] if len(token) >= 6 else token
        if token in combined or stem in combined:
            return True

    return False


def clean_report_markdown(text: str) -> str:
    """
    Normalizes LLM-generated Markdown headings so subheadings render cleanly
    without literal `#` characters (e.g. from indented, escaped, or bold-wrapped
    `####` headings).
    """
    if not text:
        return ""

    cleaned_lines: List[str] = []
    for line in text.splitlines():
        # 1. Strip leading spaces/tabs before a Markdown heading (avoids 4-space code blocks)
        line = re.sub(r"^[ \t]+(\*{0,2}\\?#{1,6}\s+)", r"\1", line)
        # 2. Unescape leading \# headings
        line = re.sub(r"^\\(#{1,6})(\s+)", r"\1\2", line)
        # 3. Unwrap **### Heading** or *### Heading*
        line = re.sub(r"^\*{1,2}\s*(#{1,6})\s+(.+?)\s*\*{1,2}$", r"\1 \2", line)
        # 4. Collapse duplicated heading prefixes such as "### #### Heading"
        line = re.sub(r"^(#{1,6})\s+#{1,6}\s+", r"\1 ", line)
        # 5. Normalize level-4+ headings (####, #####, ######) down to ###
        line = re.sub(r"^#{4,6}\s+", "### ", line)
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def _split_report_body_and_refs(report: str) -> tuple[str, bool]:
    """Splits a Markdown report into the body before `### References` and whether a References section existed."""
    if not report:
        return "", False
    match = re.search(r"(?im)^#{2,3}\s+References\s*$", report)
    if not match:
        return report.rstrip(), False
    return report[: match.start()].rstrip(), True


def _extract_inline_citation_ids(text: str) -> set[int]:
    """Extracts numeric inline citation IDs like `[1]`, `[2, 5]`, `[2-4]` (ignoring Markdown links)."""
    cited_set: set[int] = set()
    bracket_pattern = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\](?!\()")
    for match in bracket_pattern.finditer(text or ""):
        token_group = match.group(1)
        for part in re.split(r"\s*,\s*", token_group):
            range_match = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", part.strip())
            if range_match:
                start_num = int(range_match.group(1))
                end_num = int(range_match.group(2))
                if start_num <= end_num and (end_num - start_num) <= 50:
                    cited_set.update(range(start_num, end_num + 1))
                else:
                    cited_set.add(start_num)
                    cited_set.add(end_num)
            elif part.strip().isdigit():
                cited_set.add(int(part.strip()))
    return cited_set


def filter_cited_references(report: str, sources: List[SourceItem]) -> str:
    """
    Rebuilds the `### References` section deterministically so ONLY sources
    actually cited inline in the report body appear, preserving exact `[n]` IDs.
    """
    if not report or not sources:
        return report

    body, has_refs = _split_report_body_and_refs(report)
    if not has_refs and not body:
        return report

    cited_ids = _extract_inline_citation_ids(body)
    source_map = {s.id: s for s in sources}
    cited_sources = [source_map[sid] for sid in sorted(cited_ids) if sid in source_map]

    if not cited_sources:
        return body

    ref_lines = ["### References", ""]
    for src in cited_sources:
        title = " ".join((src.title or "Untitled").split())
        has_http = (src.url or "").startswith(("http://", "https://"))
        title_part = f"[{title}]({src.url})" if has_http else title
        if src.authors != "N/A":
            meta = f"{src.authors}, {src.published}" if src.published != "N/A" else src.authors
            ref_lines.append(
                f"- **[{src.id}]** {title_part} — *{src.source_type}* ({meta})"
            )
        else:
            ref_lines.append(
                f"- **[{src.id}]** {title_part} — *{src.source_type}*"
            )

    return f"{body}\n\n" + "\n".join(ref_lines)


def _normalize_url(url: str) -> str:
    """Normalizes URLs for comparison by stripping whitespace, trailing punctuation, and trailing slash."""
    cleaned = url.strip().rstrip(".,;)>")
    return cleaned.rstrip("/")


def verify_citations(report: str, sources: List[SourceItem]) -> CitationCheckResult:
    """
    Deterministically verifies every inline citation `[n]` in the report body
    and every Markdown link URL in `report` against the retrieved `sources` list.
    """
    valid_ids = {s.id for s in sources}
    valid_urls = {_normalize_url(s.url) for s in sources if s.url}

    body, _ = _split_report_body_and_refs(report or "")
    cited_set = _extract_inline_citation_ids(body)

    cited_ids = sorted(cid for cid in cited_set if cid in valid_ids)
    invalid_ids = sorted(cid for cid in cited_set if cid not in valid_ids)
    uncited_ids = sorted(sid for sid in valid_ids if sid not in cited_set)

    # Extract Markdown link targets `](https?://...)` across the full report
    url_pattern = re.compile(r"\]\((https?://[^\s)]+)\)")
    seen_urls: List[str] = []
    for match in url_pattern.finditer(report or ""):
        raw_url = match.group(1).strip()
        if raw_url not in seen_urls:
            seen_urls.append(raw_url)

    verified_urls = [u for u in seen_urls if _normalize_url(u) in valid_urls]
    unverified_urls = [u for u in seen_urls if _normalize_url(u) not in valid_urls]

    return CitationCheckResult(
        cited_ids=cited_ids,
        invalid_ids=invalid_ids,
        uncited_ids=uncited_ids,
        verified_urls=verified_urls,
        unverified_urls=unverified_urls,
        all_valid=(len(invalid_ids) == 0 and len(unverified_urls) == 0),
    )


def _escape_bibtex(text: str) -> str:
    """Escapes LaTeX/BibTeX reserved characters while keeping text readable."""
    cleaned = " ".join((text or "").split())
    for char, escaped in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_")):
        cleaned = cleaned.replace(char, escaped)
    return cleaned


def export_bibtex(sources: List[SourceItem]) -> str:
    """
    Formats retrieved ArXiv and Web `SourceItem` records into clean `@misc` BibTeX entries
    for direct import into LaTeX or Overleaf.
    """
    if not sources:
        return "% No sources available to export.\n"

    entries: List[str] = []
    for src in sources:
        title_escaped = _escape_bibtex(src.title or "Untitled")
        is_arxiv = "ArXiv" in src.source_type

        if is_arxiv:
            year_match = re.search(r"(\d{4})", src.published or "")
            year = year_match.group(1) if year_match else "2026"

            # Extract first author's last name for a standard BibTeX citation key
            first_author = (src.authors or "arxiv").split(",")[0].strip()
            if first_author.lower() in ("unknown authors", "n/a", ""):
                last_name = "arxiv"
            else:
                last_name = re.sub(r"[^a-zA-Z0-9]", "", first_author.split()[-1].lower()) or "arxiv"
            cite_key = f"{last_name}{year}_{src.id}"

            arxiv_match = re.search(r"arxiv\.org/abs/([^\s?#]+)", src.url or "")
            eprint_id = arxiv_match.group(1) if arxiv_match else ""

            authors_formatted = src.authors.replace(", et al.", " and others").replace(", ", " and ")
            authors_escaped = _escape_bibtex(authors_formatted)

            lines = [
                f"@misc{{{cite_key},",
                f"  title = {{{{{title_escaped}}}}},",
                f"  author = {{{authors_escaped}}},",
                f"  year = {{{year}}},",
            ]
            if eprint_id:
                lines.append(f"  eprint = {{{eprint_id}}},")
                lines.append("  archivePrefix = {arXiv},")
            if src.url:
                lines.append(f"  url = {{{src.url}}},")
            lines.append("}")
            entries.append("\n".join(lines))
        elif src.source_type == "Local PDF":
            cite_key = f"pdf_{src.id}"
            authors_escaped = _escape_bibtex(src.authors or "Uploaded Document")
            lines = [
                f"@misc{{{cite_key},",
                f"  title = {{{{{title_escaped}}}}},",
                f"  author = {{{authors_escaped}}},",
                "  note = {Local PDF uploaded to LitSearch},",
                "}",
            ]
            entries.append("\n".join(lines))
        else:
            cite_key = f"web_{src.id}"
            lines = [
                f"@misc{{{cite_key},",
                f"  title = {{{{{title_escaped}}}}},",
                f"  howpublished = {{\\url{{{src.url}}}}},",
                f"  note = {{Retrieved via DuckDuckGo Web Search (Query: {_escape_bibtex(src.query_used)})}},",
                "}",
            ]
            entries.append("\n".join(lines))

    return "\n\n".join(entries) + "\n"


def _to_pdf_safe_text(text: str) -> str:
    """Normalizes Unicode typography and symbols into Latin-1 safe text for built-in PDF fonts."""
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
        "\u2022": "-",
        "\u00b7": "-",
        "\u2192": "->",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u00d7": "x",
        "\u00a0": " ",
        "\u2212": "-",
    }
    cleaned = text or ""
    for src_ch, dst_ch in replacements.items():
        cleaned = cleaned.replace(src_ch, dst_ch)
    normalized = unicodedata.normalize("NFKD", cleaned)
    return normalized.encode("latin-1", "replace").decode("latin-1")


def _strip_markdown_inline(text: str) -> str:
    """Converts inline Markdown links and formatting markers into plain readable text."""
    out = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", r"\1 (\2)", text or "")
    out = re.sub(r"\*\*(.+?)\*\*", r"\1", out)
    out = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"\1", out)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    return " ".join(out.split())


def export_report_pdf(report_markdown: str, topic: str = "") -> bytes:
    """
    Renders the synthesized Markdown report into a clean, A4 PDF document
    using `fpdf2` (pure Python, no system dependencies).
    """
    if FPDF is None:
        raise RuntimeError("fpdf2 is not installed. Run `pip install fpdf2` to enable PDF export.")

    class _LitSearchPDF(FPDF):
        def footer(self) -> None:
            self.set_y(-14)
            self.set_font("Helvetica", "I", 8.5)
            self.set_text_color(100, 116, 139)
            self.cell(0, 8, f"Page {self.page_no()}/{{nb}}", align="C")

    pdf = _LitSearchPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_margins(left=18, top=18, right=18)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    if topic:
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(100, 116, 139)
        pdf.multi_cell(
            w=pdf.epw,
            h=4.5,
            text=_to_pdf_safe_text(f"LitSearch Synthesis Report | Topic: {topic}"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(2)

    lines = (report_markdown or "").splitlines()
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            pdf.ln(2.5)
            continue

        if line.startswith("## ") or line.startswith("# "):
            heading = re.sub(r"^#{1,2}\s+", "", line)
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 14.5)
            pdf.set_text_color(15, 23, 42)
            pdf.multi_cell(
                w=pdf.epw,
                h=7.0,
                text=_to_pdf_safe_text(_strip_markdown_inline(heading)),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(2)
        elif line.startswith("### ") or line.startswith("#### "):
            subheading = re.sub(r"^#{3,6}\s+", "", line)
            pdf.ln(2.5)
            pdf.set_font("Helvetica", "B", 11.5)
            pdf.set_text_color(30, 41, 59)
            pdf.multi_cell(
                w=pdf.epw,
                h=6.0,
                text=_to_pdf_safe_text(_strip_markdown_inline(subheading)),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(1)
        elif re.match(r"^[-*]\s+", line):
            bullet_body = re.sub(r"^[-*]\s+", "", line)
            pdf.set_font("Helvetica", "", 10.0)
            pdf.set_text_color(30, 41, 59)
            pdf.multi_cell(
                w=pdf.epw,
                h=5.2,
                text=_to_pdf_safe_text("  - " + _strip_markdown_inline(bullet_body)),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(0.8)
        else:
            pdf.set_font("Helvetica", "", 10.2)
            pdf.set_text_color(30, 41, 59)
            pdf.multi_cell(
                w=pdf.epw,
                h=5.4,
                text=_to_pdf_safe_text(_strip_markdown_inline(line)),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(1.2)

    return bytes(pdf.output())
