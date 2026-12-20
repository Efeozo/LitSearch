# LitSearch: Literature & Web Synthesis Agent

LitSearch is a minimalist, modular **Agentic AI Research Assistant** built in Python for academic literature synthesis and university coursework demonstrations.

Instead of hiding logic inside heavy black-box frameworks, LitSearch implements an **explicit 4-stage Agentic Workflow** (with optional Human-in-the-Loop query review, local PDF upload, live streaming synthesis, deterministic citation verification, and follow-up Q&A with dynamic search) using the official **Google GenAI SDK (`google-genai`)**, **Pydantic Structured Outputs**, **DuckDuckGo (`ddgs`)**, **ArXiv (`arxiv`)**, **PyPDF (`pypdf`)**, and **Streamlit**.

---

## Agentic Architecture Overview

```mermaid
flowchart LR
    User(["User Research Topic + Optional PDFs"]) --> Step1["Step 1: Planner\n(Structured JSON Queries)"]
    Step1 -->|Optional HITL Review| Step2["Step 2: Multi-Source Retrieval\n(ddgs Web + ArXiv + Local PDFs)"]
    Step2 -->|Filtered Sources| Step3{"Step 3: Reflection\n(Coverage Sufficient?)"}
    Step3 -->|No: Gap Found\n1 Follow-Up Query| Step2
    Step3 -->|Yes / Graceful Skip| Step4["Step 4: Streaming Synthesizer\n(Markdown + Cited References)"]
    Step4 --> Verify["Deterministic Citation Verifier\n(IDs & URLs Checked)"]
    Verify --> Workspace(["Report / Sources & Matrix / Trace & Critic / Ask Sources"])
```

### Key Architectural Components (`agent.py`, `history.py`, `app.py`)

| Stage / Feature | Implementation | What It Does |
| :--- | :--- | :--- |
| **Step 1: Planner** | `plan_research` (`ResearchPlanSchema`) | Breaks the user's topic into 3 complementary queries covering core theory, methodology, and challenges. Supports optional **Human-in-the-Loop (HITL)** query editing before retrieval. |
| **Step 2: Multi-Source Retrieval** | `search_web_ddg`, `search_arxiv_papers`, `extract_pdf_source` | Queries live web pages via `ddgs` (`safesearch="on"`, `region="us-en"`, deterministic NSFW/off-topic filters, and title sanitizer), scholarly papers via `arxiv`, and up to 2 uploaded local PDFs via `pypdf` (8,000-char head+tail extraction). |
| **Step 3: Reflection / Evaluator** | `reflect_on_sources` (`ReflectionSchema`) | Critiques gathered evidence for missing perspectives and triggers 1 follow-up search if needed, with graceful degradation directly to Step 4 if the API is overloaded. |
| **Step 4: Streaming Synthesizer** | `synthesize_report_stream` & `_call_gemini` | Streams a formal academic report live using a resilient multi-model fallback chain (`gemini-4-hydrogen` -> `gemini-3.8-flash` -> `gemini-3.6-flash` -> `gemini-3.5-flash-lite`) with mid-stream recovery and preserved Step 2/3 state on failure. |
| **Deterministic Verification & Exports** | `verify_citations`, `filter_cited_references`, `export_bibtex` | Ensures the report's References list includes only cited `[n]` sources, validates every inline ID and URL at zero API cost, and exports clean `.md` and `.bib` files. |
| **Ask Sources (Follow-Up Q&A)** | `route_followup_question`, `answer_followup_question` | Chat tab that routes each follow-up question: answers directly from existing sources if sufficient, or executes a dynamic targeted search before answering. |
| **On-Demand Academic Tools** | `generate_literature_matrix`, `run_claim_critic` | Extracts a structured comparison table (`Title`, `Year`, `Method`, `Key Finding`) in the Sources tab and audits report claims against raw excerpts in the Agent Trace tab without slowing down normal runs. |
| **Local History Persistence** | `history.py` (`.litsearch_history.json`) | Saves completed runs (including sources, chat history, matrix, and critic output) locally so refreshing never loses work. |

---

## Project Structure

```text
agentic-research-assistant/
├── app.py                   # Minimalist Streamlit UI (4 tabs, HITL, PDF upload, streaming)
├── agent.py                 # Core 4-step ResearchAgent, safety/relevance filters, PDF, BibTeX & Phase 2 tools
├── history.py               # JSON-backed local persistence (.litsearch_history.json)
├── .streamlit/config.toml   # Clean light theme and minimal toolbar configuration
├── requirements.txt         # Python dependencies
├── .env.example             # Template for GEMINI_API_KEY
└── README.md                # Project documentation and presentation guide
```

---

## Quick Start & Installation

### 1. Create and Activate Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Your Google Gemini API Key

Get an API key from [Google AI Studio](https://aistudio.google.com/app/apikey), copy `.env.example` to `.env`, and add your key:

```bash
cp .env.example .env
# Edit .env:
# GEMINI_API_KEY=AIzaSyYourKeyHere
```

If `.env` is configured, LitSearch loads the key automatically and hides the API key input from the sidebar.

### 4. Run the Application

```bash
streamlit run app.py
```

Open **[http://localhost:8501](http://localhost:8501)** in your browser. Press `Ctrl + C` in the terminal to stop the server.

---

## Class Presentation Walkthrough

1. **Controlled Agency (HITL):** Enable *"Review queries before searching"* in Settings to show the class how a researcher can inspect and edit the Planner's generated queries before retrieval.
2. **Hybrid Local + Live RAG:** Upload 1-2 local PDFs in the sidebar alongside a live query to demonstrate unified synthesis across private documents, ArXiv preprints, and web articles.
3. **Resilience & Deterministic Guardrails:** Open the **Agent Trace** tab to walk through the Planner JSON, Reflection evaluation, deterministic `[n]`/URL verification, and run the on-demand **Claim Critic**.
4. **Structured Academic Output:** In **Sources**, click **Generate Literature Matrix** to show a structured comparison table with CSV export; in **Report**, export both **Markdown** and **BibTeX (`.bib`)**.
5. **Dynamic Follow-Up Q&A:** In **Ask Sources**, ask both a source-grounded question (e.g., *"Compare [1] and [3]"* — answered without extra searches) and a new-angle question to show dynamic tool routing in action.
