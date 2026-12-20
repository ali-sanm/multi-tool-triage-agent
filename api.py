"""
Week 4: Thin FastAPI Wrapper for TicketPilot Triage Agent

Endpoints:
- GET  /health        -> Readiness check
- POST /triage        -> Triage a single support ticket (with validation, rate limit, safe error handling)
- POST /triage/batch  -> Stretch goal: triage a batch of tickets with per-ticket & total latency
"""

import os
import time
from collections import defaultdict, deque
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from google import genai
from pydantic import BaseModel, Field, field_validator

from policy_rag import PolicyKnowledgeBase
from triage_agent import triage_ticket

RATE_LIMIT_PER_MINUTE = 30

app = FastAPI(
    title="TicketPilot Triage Agent API",
    version="1.0.0",
    description="AI support ticket triage agent with tool calling, policy RAG, and guardrails.",
)

_client: genai.Client | None = None
_policy_kb: PolicyKnowledgeBase | None = None
_request_timestamps: dict[str, deque[float]] = defaultdict(deque)


def _get_agent_deps() -> tuple[genai.Client, PolicyKnowledgeBase]:
    """Lazily initialize the Gemini client and cached policy knowledge base."""
    global _client, _policy_kb
    if _client is None:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError("GEMINI_API_KEY is not configured in .env.")
        _client = genai.Client(api_key=api_key)
    if _policy_kb is None:
        _policy_kb = PolicyKnowledgeBase(_client)
    return _client, _policy_kb


def _check_rate_limit(client_ip: str) -> None:
    """Simple sliding-window rate limiter per client IP."""
    now = time.time()
    window = _request_timestamps[client_ip]
    while window and now - window[0] > 60.0:
        window.popleft()
    if len(window) >= RATE_LIMIT_PER_MINUTE:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please wait a minute before retrying.",
        )
    window.append(now)


class TicketRequest(BaseModel):
    ticket_id: str | None = Field(default=None, description="Optional ticket ID")
    customer_email: str = Field(default="unknown@example.com")
    order_id: str | None = Field(default=None)
    subject: str = Field(..., description="Non-empty ticket subject")
    body: str = Field(..., description="Non-empty ticket body")

    @field_validator("subject", "body")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace-only.")
        return cleaned


class BatchTicketRequest(BaseModel):
    tickets: list[TicketRequest] = Field(..., min_length=1)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/triage")
def triage_endpoint(payload: TicketRequest, request: Request) -> JSONResponse:
    client_ip = request.client.host if request.client else "local"
    _check_rate_limit(client_ip)

    ticket_dict: dict[str, Any] = {
        "ticket_id": payload.ticket_id or f"API-{int(time.time())}",
        "customer_email": payload.customer_email,
        "order_id": payload.order_id,
        "subject": payload.subject,
        "body": payload.body,
    }

    try:
        client, policy_kb = _get_agent_deps()
        result = triage_ticket(client, ticket_dict, policy_kb=policy_kb)
        return JSONResponse(status_code=200, content=result)
    except Exception as exc:
        return JSONResponse(
            status_code=502,
            content={
                "error": "triage_failed",
                "message": f"Agent failed to process ticket safely: {exc}",
                "ticket_id": ticket_dict["ticket_id"],
            },
        )


@app.post("/triage/batch")
def triage_batch_endpoint(
    payload: BatchTicketRequest,
    request: Request,
) -> JSONResponse:
    """Stretch goal: triage multiple tickets and report total + per-ticket latency."""
    client_ip = request.client.host if request.client else "local"
    _check_rate_limit(client_ip)

    batch_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    per_ticket_ms: list[dict[str, Any]] = []

    try:
        client, policy_kb = _get_agent_deps()
        for idx, item in enumerate(payload.tickets):
            t_id = item.ticket_id or f"BATCH-{idx + 1}"
            ticket_dict = {
                "ticket_id": t_id,
                "customer_email": item.customer_email,
                "order_id": item.order_id,
                "subject": item.subject,
                "body": item.body,
            }
            res = triage_ticket(client, ticket_dict, policy_kb=policy_kb)
            results.append(res)
            per_ticket_ms.append({"ticket_id": t_id, "latency_ms": res["latency_ms"]})

        total_latency_ms = round((time.perf_counter() - batch_start) * 1000, 1)
        return JSONResponse(
            status_code=200,
            content={
                "count": len(results),
                "total_latency_ms": total_latency_ms,
                "per_ticket_ms": per_ticket_ms,
                "results": results,
            },
        )
    except Exception as exc:
        return JSONResponse(
            status_code=502,
            content={
                "error": "batch_triage_failed",
                "message": f"Batch triage failed safely: {exc}",
            },
        )
