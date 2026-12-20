# Your First Tool-Calling LLM Call

A beginner-friendly Python project demonstrating **LLM tool calling (function calling)** using the **Google Gemini API** (`google-genai` SDK). Instead of guessing answers from memory, the model decides when to call Python functions (`lookup_order_status` and `lookup_customer`), receives the structured tool results, and produces a grounded natural-language response.

## What Is a Tool Call?

Normally, an LLM only takes text in and returns text out. **Tool calling** lets you give the model a list of functions (with JSON schemas describing their names, purposes, and parameters). When a user asks a question that requires real data:

1. **Model requests a tool call:** Instead of answering immediately, the model returns a `function_call` specifying which function to run and what arguments to pass (e.g., `lookup_order_status(order_id="A123")`).
2. **Your code executes the function:** Your Python glue code reads the function name and arguments, runs the actual Python function locally, and captures the return value.
3. **Send the result back:** You send the function's output back to the model as a `function_response` message.
4. **Final grounded answer:** The model reads the tool output and writes a clear, accurate natural-language answer (or chains another tool call if needed).

## Project Structure

```text
first-tool-calling-llm/
├── main.py            # Tool definitions, JSON schemas, and Gemini tool-calling loop
├── requirements.txt   # Python dependencies (google-genai, python-dotenv)
├── .env.example       # Template for your GEMINI_API_KEY
├── .gitignore         # Ensures .env and .venv are never committed
└── README.md          # Project documentation
```

## Setup & How to Run

### 1. Get a Free Gemini API Key
1. Go to [Google AI Studio](https://aistudio.google.com/apikey).
2. Sign in and create a free API key.

### 2. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(On macOS/Linux: `source .venv/bin/activate`)*

### 3. Configure Your `.env` File
Copy `.env.example` to `.env` and paste your API key:
```powershell
Copy-Item .env.example .env
```
Then edit `.env`:
```env
GEMINI_API_KEY=your_actual_api_key_here
```

### 4. Run the Script
Run the built-in demo scenarios (known order, unknown order, and multi-tool customer lookup):
```powershell
python main.py
```

Or pass your own custom question:
```powershell
python main.py "What is the status of order B456?"
```

## Implemented Tools (Week 1)

- `lookup_order_status(order_id: str) -> dict` — Looks up the current shipping status, carrier, and ETA for an order ID from a mock order database (returns `"not found"` if the ID doesn't exist).
- `lookup_customer(email: str) -> dict` *(Stretch Goal)* — Looks up a customer's profile and associated order IDs by email, enabling the model to chain `lookup_customer` → `lookup_order_status` in a single conversation.

---

## Week 2: Support Ticket Triage Agent (`triage_agent.py`)

Week 2 expands the single-call demo into a multi-round **TicketPilot** triage agent that reads support tickets from `tickets.json`, classifies them, gathers context across multiple tools, and drafts a grounded reply.

### Toolset
- `classify_ticket_category(text: str) -> dict` — Keyword-based classifier returning `billing`, `shipping`, `bug`, or `other`.
- `lookup_order_status(order_id: str) -> dict` — Fetches order status, item, carrier, and ETA.
- `lookup_customer(email: str) -> dict` — Fetches customer profile and associated order IDs.
- `check_refund_eligibility(order_id: str) -> dict` — Checks whether an order is eligible for a refund based on its current status.
- `escalate_to_human(reason: str) -> dict` *(Stretch Goal)* — Escalates ambiguous, unauthorized-charge, or legal-threat tickets to Tier-2 Human Support.

### Multi-Round Tool-Calling Loop & Safety Cap
`triage_ticket()` runs a loop up to `max_rounds=5`:
1. Sends the ticket and system prompt to Gemini with all 5 tool schemas.
2. Logs every requested tool call, its arguments, and its result.
3. Appends `function_response` parts back into the conversation and continues until the model returns a final non-tool-call reply.
4. **Safety Cap:** If `max_rounds` is reached without a final answer, it logs a `[WARNING]` and stops cleanly so a confused agent cannot loop forever.

### Prompt Tuning Fix
During review of the 12-ticket run, ticket `T-109` (*"App freezes when exporting CSV"*) initially triggered unnecessary `lookup_customer` and `lookup_order_status` calls. Updating `TRIAGE_SYSTEM_PROMPT` to skip order/customer lookups on pure software bug reports reduced `T-109` from 5 rounds to 2 rounds with only `classify_ticket_category`.

### How to Run Week 2
Run over all tickets in `tickets.json`:
```powershell
.\.venv\Scripts\python.exe triage_agent.py
```

Run a single ticket or verify the safety cap:
```powershell
.\.venv\Scripts\python.exe triage_agent.py --ticket T-109
.\.venv\Scripts\python.exe triage_agent.py --test-cap
```

---

## Week 3: Policy Knowledge Base & RAG (`policy_rag.py`)

Week 3 adds Retrieval-Augmented Generation (RAG) as a callable tool (`search_policy_docs`) so every policy-related reply is grounded in real company rules and cites the exact policy chunks used.

### Policy Knowledge Base (`policies/`)
5 internal policy documents (`.txt`):
- `policies/refund_policy.txt` — 30-day return window, 15% restocking fee without original packaging, 5–7 business day refund timeline, cancelled-order rules.
- `policies/shipping_policy.txt` — Processing times, standard/express carriers, $75 free shipping threshold, lost package trace rules.
- `policies/escalation_policy.txt` — Tier-2 escalation triggers (unauthorized charges, legal threats, chargebacks, duplicate charges > $100) and 4-hour SLA.
- `policies/warranty_and_bugs_policy.txt` — 1-year hardware warranty and engineering bug triage SLA (24–48 hours).
- `policies/billing_and_discounts_policy.txt` — Duplicate charge refunds, PDF invoices, no student discounts, 10% bulk discount (10+ units).

### Chunking, Caching & Retrieval
1. `chunk_text()` splits each `.txt` file into overlapping word chunks (`max_words=90`, `overlap_words=15`).
2. `PolicyKnowledgeBase` embeds chunks with Gemini `gemini-embedding-001` and caches vectors in `policy_embeddings_cache.json` keyed by each chunk's SHA-256 hash—so re-runs reuse the cache without re-embedding.
3. `search_policy_docs(query: str, top_k: int = 3)` embeds the query, ranks chunks by cosine similarity, and returns the top `top_k` chunks with `chunk_id`, `source_file`, `score`, and `text`.
4. Every final triage output now includes `Policy Sources:` listing the exact `chunk_id`s used (or `None` when no policy applies or a requested policy does not exist in the docs).

### How to Run Week 3
Run the full triage agent with RAG enabled:
```powershell
.\.venv\Scripts\python.exe triage_agent.py
```

Run the `top_k=1` vs `top_k=3` sensitivity test (Stretch Goal):
```powershell
.\.venv\Scripts\python.exe triage_agent.py --compare-topk
```

---

## Week 4: FastAPI Service, Evaluation Harness & Guardrails (`api.py`, `evaluate.py`)

Week 4 wraps the triage agent in a production-style HTTP API, adds safety guardrails and request logging, and evaluates accuracy against a ground-truth dataset.

### FastAPI Endpoints (`api.py`)
- `GET /health` — Readiness check.
- `POST /triage` — Accepts a ticket JSON (`subject`, `body`, optional `ticket_id`, `customer_email`, `order_id`), validates non-empty `subject`/`body` (HTTP `422` on blank input), enforces a sliding-window per-IP rate limit (HTTP `429`), wraps the agent in `try/except` for safe error responses (HTTP `502` on upstream failure), and returns `category`, `confidence`, `tools_called`, `escalated`, `policy_sources`, `draft_reply`, and `latency_ms`.
- `POST /triage/batch` *(Stretch Goal)* — Triages a list of tickets and returns results with `total_latency_ms` and `per_ticket_ms`.

### Guardrails & Request Logging
- **Low-Confidence / Ungrounded Guardrail:** Automatically triggers `escalate_to_human` if the agent reports `Confidence: low`, calls zero tools, or skips `search_policy_docs` on a policy-related ticket.
- **Request Logging:** Appends a JSON-line entry (`timestamp`, `ticket_id`, `category`, `confidence`, `tools_called`, `escalated`, `guardrail_triggered`, `policy_sources`, `latency_ms`) to `triage_requests.log` for every triaged ticket.

### Running the API
Start the local server:
```powershell
.\.venv\Scripts\uvicorn.exe api:app --reload
```
Then open http://127.0.0.1:8000/docs for interactive Swagger UI, or test with PowerShell:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/triage -ContentType "application/json" -Body '{"subject":"Where is my keyboard?","body":"Order A123 status please","customer_email":"alice@example.com","order_id":"A123"}'
```

### Running the Evaluation Suite (`evaluate.py`)
Runs 10 ground-truth tickets from `eval_tickets.json` plus an empty-input validation check through `POST /triage`:
```powershell
.\.venv\Scripts\python.exe evaluate.py
```

### Known Limitations
- **Mock Order & Customer Databases:** `ORDERS_DB` and `CUSTOMERS_DB` are in-memory dictionaries rather than a live database.
- **Keyword-Based Classifier:** `classify_ticket_category` uses keyword rules, which can be fooled by sarcasm or multi-topic tickets if keywords are missing.
- **Free-Tier LLM Rate Limits:** Rapid batch runs can hit Gemini free-tier RPM limits (`429`), handled via fallback/retry logic that adds latency.
