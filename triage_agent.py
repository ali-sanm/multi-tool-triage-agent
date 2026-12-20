"""
Week 2: Support Ticket Triage Agent (TicketPilot)

Builds on Week 1 by turning a single tool call into a multi-round triage agent:
- Reads support tickets from tickets.json
- Uses a 5-tool workflow (classify, lookup order, lookup customer, refund check, escalate)
- Enforces a safety cap (max_rounds=5) so a confused agent cannot loop forever
- Logs every tool call, arguments, and result to the console
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types

from main import (
    ORDERS_DB,
    generate_with_retry,
    lookup_customer,
    lookup_order_status,
)
from policy_rag import PolicyKnowledgeBase

# ---------------------------------------------------------------------------
# 1. Week 2 Tools (Classifier, Refund Eligibility, Human Escalation)
# ---------------------------------------------------------------------------

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "bug": [
        "bug",
        "crash",
        "error",
        "freeze",
        "freezes",
        "disconnect",
        "disconnecting",
        "firmware",
        "glitch",
    ],
    "billing": [
        "charge",
        "charged",
        "billing",
        "invoice",
        "payment",
        "refund",
        "credit card",
        "unauthorized",
        "discount",
        "discounts",
        "pricing",
        "bulk",
    ],
    "shipping": [
        "shipping",
        "shipped",
        "delivery",
        "carrier",
        "transit",
        "package",
        "lost",
        "arrive",
        "arriving",
        "where is my",
    ],
}


def classify_ticket_category(text: str) -> dict[str, Any]:
    """Classify a support ticket into billing, shipping, bug, or other using keyword rules."""
    lowered = text.lower()
    scores: dict[str, list[str]] = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        matched = [kw for kw in keywords if kw in lowered]
        if matched:
            scores[category] = matched

    if not scores:
        return {"category": "other", "matched_keywords": []}

    best_category = max(scores, key=lambda cat: len(scores[cat]))
    return {
        "category": best_category,
        "matched_keywords": scores[best_category],
    }


def check_refund_eligibility(order_id: str) -> dict[str, Any]:
    """Check whether an order is eligible for a refund based on its current status."""
    normalized_id = order_id.strip().upper()
    order = ORDERS_DB.get(normalized_id)
    if order is None:
        return {
            "order_id": order_id,
            "eligible": False,
            "status": "not found",
            "reason": f"No order found with ID '{order_id}'.",
        }

    status = order["status"]
    if status == "Delivered":
        return {
            "order_id": normalized_id,
            "eligible": True,
            "status": status,
            "reason": "Order was delivered within the 30-day return window.",
        }
    if status in ("Processing", "Shipped", "In Transit", "Out for Delivery"):
        return {
            "order_id": normalized_id,
            "eligible": True,
            "status": status,
            "reason": (
                f"Order is currently '{status}' and can be cancelled/refunded upon request."
            ),
        }
    if status == "Cancelled":
        return {
            "order_id": normalized_id,
            "eligible": False,
            "status": status,
            "reason": (
                "Order is already cancelled; no additional refund is needed unless a duplicate charge occurred."
            ),
        }

    return {
        "order_id": normalized_id,
        "eligible": False,
        "status": status,
        "reason": f"Manual review required for order status '{status}'.",
    }


def escalate_to_human(reason: str) -> dict[str, Any]:
    """Escalate a complex, ambiguous, or high-risk ticket to a human support agent."""
    return {
        "escalated": True,
        "queue": "Tier-2 Human Support",
        "reason": reason,
    }


TRIAGE_TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "classify_ticket_category": classify_ticket_category,
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
}


# ---------------------------------------------------------------------------
# 2. Tool JSON Schemas & Agent System Prompt
# ---------------------------------------------------------------------------

TRIAGE_TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="classify_ticket_category",
            description=(
                "Classify a support ticket into 'billing', 'shipping', 'bug', or 'other' "
                "based on the ticket subject and body text."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The combined ticket subject and body text.",
                    }
                },
                "required": ["text"],
            },
        ),
        types.FunctionDeclaration(
            name="lookup_order_status",
            description=(
                "Look up the current shipping status, item, carrier, and "
                "estimated delivery date of an order by its order ID."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The unique order identifier, e.g. 'A123'.",
                    }
                },
                "required": ["order_id"],
            },
        ),
        types.FunctionDeclaration(
            name="lookup_customer",
            description=(
                "Look up a customer's profile and their list of order IDs "
                "using their email address."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "email": {
                        "type": "string",
                        "description": "The customer's email address.",
                    }
                },
                "required": ["email"],
            },
        ),
        types.FunctionDeclaration(
            name="check_refund_eligibility",
            description=(
                "Check whether an order is eligible for a refund based on its order ID "
                "and current status."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The unique order identifier, e.g. 'B456'.",
                    }
                },
                "required": ["order_id"],
            },
        ),
        types.FunctionDeclaration(
            name="escalate_to_human",
            description=(
                "Escalate a ticket to a human support agent when the request is ambiguous, "
                "involves legal threats or unauthorized charges, or cannot be resolved with tools."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Short explanation of why human escalation is needed.",
                    }
                },
                "required": ["reason"],
            },
        ),
        types.FunctionDeclaration(
            name="search_policy_docs",
            description=(
                "Search company policy documents (refund, shipping, escalation, warranty/bugs, "
                "billing/discounts) for rules relevant to the customer's question."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query describing the policy topic or rule needed.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top matching policy chunks to return (default: 3).",
                    },
                },
                "required": ["query"],
            },
        ),
    ]
)

TRIAGE_SYSTEM_PROMPT = """You are TicketPilot, an AI support ticket triage agent.

Your job is to read each incoming support ticket, gather all needed context using your tools (including company policy docs), and then produce a clear category, policy sources, and short draft reply.

Follow these rules strictly:
1. Always call `classify_ticket_category` first (and you may call `search_policy_docs` in the same round when a policy rule is needed).
2. Gather context before replying:
   - If an `order_id` is provided or mentioned AND the ticket is about an order, shipping, or refund, call `lookup_order_status`.
   - If the customer asks about their orders or a billing charge without an `order_id`, call `lookup_customer` with their email, then call `lookup_order_status` for their orders.
   - Do NOT call `lookup_customer` or `lookup_order_status` for pure software bug reports (e.g., app crashes or freezes) or general inquiries that do not mention an order or billing issue.
   - Always check BOTH `lookup_order_status` and `check_refund_eligibility` before replying about a refund.
   - Always call `search_policy_docs` before drafting any reply that mentions a refund, shipping deadline, warranty, discount, escalation SLA, or any company policy rule.
3. Escalate when uncertain or high-risk:
   - Always call `search_policy_docs` for escalation rules/SLA before calling `escalate_to_human`.
   - Call `escalate_to_human` if the ticket involves unauthorized charges, legal threats, duplicate charges exceeding $100, or conflicting/ambiguous information you cannot verify.
   - Do NOT escalate routine duplicate-charge or invoice requests unless the charge exceeds $100 or is unauthorized; instead cite the 3 to 5 business day refund rule.
   - If the ticket is too vague, ambiguous, or contradictory to classify or answer reliably, set Confidence to `low` and call `escalate_to_human`.
4. Ground every policy claim in retrieved chunks:
   - Never guess order statuses, refund rules, or company policies.
   - If `search_policy_docs` does not contain a rule answering the user's policy question (for example, a policy that doesn't exist in our docs), state honestly that you cannot confirm that policy rather than inventing a rule.
5. Once you have finished calling tools, respond in this exact format:
Category: <billing|shipping|bug|other>
Confidence: <high|medium|low>
Escalated: <Yes|No>
Policy Sources: <comma-separated chunk_id values used from search_policy_docs, or None>
Draft Reply: <short, polite, tool-grounded reply citing the real policy rule when applicable>
"""


# ---------------------------------------------------------------------------
# 3. Multi-Round Tool-Calling Loop with Safety Cap
# ---------------------------------------------------------------------------


def format_ticket_prompt(ticket: dict[str, Any]) -> str:
    """Format a ticket dictionary into a structured prompt for the triage agent."""
    return (
        f"Ticket ID: {ticket['ticket_id']}\n"
        f"Customer Email: {ticket['customer_email']}\n"
        f"Order ID: {ticket.get('order_id') or 'Not provided'}\n"
        f"Subject: {ticket['subject']}\n"
        f"Body: {ticket['body']}"
    )


def parse_agent_output(raw_text: str) -> dict[str, str]:
    """Extract Category, Confidence, Escalated, Policy Sources, and Draft Reply."""
    category = "unknown"
    confidence = "medium"
    escalated = "No"
    policy_sources = "None"
    reply_lines: list[str] = []
    in_reply = False

    for line in raw_text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("category:"):
            category = stripped.split(":", 1)[1].strip().lower()
            in_reply = False
        elif stripped.lower().startswith("confidence:"):
            confidence = stripped.split(":", 1)[1].strip().lower()
            in_reply = False
        elif stripped.lower().startswith("escalated:"):
            escalated = stripped.split(":", 1)[1].strip()
            in_reply = False
        elif stripped.lower().startswith("policy sources:"):
            policy_sources = stripped.split(":", 1)[1].strip()
            in_reply = False
        elif stripped.lower().startswith("draft reply:"):
            first_part = stripped.split(":", 1)[1].strip()
            if first_part:
                reply_lines.append(first_part)
            in_reply = True
        elif in_reply:
            reply_lines.append(line)

    draft_reply = "\n".join(reply_lines).strip() if reply_lines else raw_text.strip()
    return {
        "category": category,
        "confidence": confidence,
        "escalated": escalated,
        "policy_sources": policy_sources,
        "draft_reply": draft_reply,
    }


POLICY_TRIGGER_KEYWORDS = (
    "refund",
    "return",
    "shipping",
    "delivery",
    "policy",
    "warranty",
    "discount",
    "charge",
    "invoice",
    "billing",
)

REQUEST_LOG_PATH = Path("triage_requests.log")


def log_triage_request(record: dict[str, Any], log_path: Path = REQUEST_LOG_PATH) -> None:
    """Append a structured JSON-line request log entry for later review."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticket_id": record["ticket_id"],
        "category": record["category"],
        "confidence": record.get("confidence", "medium"),
        "tools_called": record["tools_called"],
        "escalated": record["escalated"],
        "guardrail_triggered": record.get("guardrail_triggered", False),
        "policy_sources": record.get("policy_sources", "None"),
        "latency_ms": record.get("latency_ms", 0.0),
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _apply_guardrails(
    ticket: dict[str, Any],
    parsed: dict[str, str],
    tools_called: list[str],
    escalated_by_tool: bool,
) -> tuple[bool, str | None]:
    """Enforce safe failure guardrails when confidence is low or tools are skipped."""
    combined_text = f"{ticket['subject']} {ticket['body']}".lower()
    is_policy_ticket = any(kw in combined_text for kw in POLICY_TRIGGER_KEYWORDS)

    reason: str | None = None
    if parsed["confidence"] == "low":
        reason = "Guardrail triggered: agent reported low confidence."
    elif len(tools_called) == 0:
        reason = "Guardrail triggered: agent called zero tools before replying."
    elif is_policy_ticket and "search_policy_docs" not in tools_called:
        reason = "Guardrail triggered: policy-related ticket skipped search_policy_docs."

    if reason and not escalated_by_tool:
        escalate_to_human(reason)
        tools_called.append("escalate_to_human")
        return True, reason

    return False, None


def triage_ticket(
    client: genai.Client,
    ticket: dict[str, Any],
    policy_kb: PolicyKnowledgeBase | None = None,
    max_rounds: int = 5,
    forced_top_k: int | None = None,
) -> dict[str, Any]:
    """Run the multi-round tool-calling loop for a single ticket with a safety cap."""
    ticket_id = ticket["ticket_id"]
    print("\n" + "=" * 72)
    print(f"TICKET {ticket_id}: {ticket['subject']}")
    print("=" * 72)

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=format_ticket_prompt(ticket))],
        )
    ]

    config = types.GenerateContentConfig(
        tools=[TRIAGE_TOOLS],
        temperature=0.0,
        system_instruction=TRIAGE_SYSTEM_PROMPT,
    )

    tools_called: list[str] = []
    retrieved_chunks: list[str] = []
    escalated_by_tool = False
    start_time = time.perf_counter()

    for round_num in range(1, max_rounds + 1):
        response = generate_with_retry(client, contents, config)

        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

        # No tool calls -> final natural-language answer
        if not response.function_calls:
            final_text = response.text or ""
            parsed = parse_agent_output(final_text)
            guardrail_triggered, guardrail_reason = _apply_guardrails(
                ticket, parsed, tools_called, escalated_by_tool
            )
            if escalated_by_tool or guardrail_triggered:
                parsed["escalated"] = "Yes"
            if guardrail_triggered:
                print(f"[GUARDRAIL] {guardrail_reason}")
                parsed["draft_reply"] = (
                    "I am not fully confident I can answer this safely without human "
                    "review, so I have escalated your ticket to our Tier-2 support team."
                )

            latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
            print(f"\n[Final Output | Round {round_num} | {latency_ms}ms]")
            print(f"Category:       {parsed['category']}")
            print(f"Confidence:     {parsed['confidence']}")
            print(f"Tools Used:     {tools_called}")
            print(f"Escalated:      {parsed['escalated']}")
            print(f"Policy Sources: {parsed['policy_sources']}")
            print(f"Draft Reply:    {parsed['draft_reply']}")

            record = {
                "ticket_id": ticket_id,
                "category": parsed["category"],
                "confidence": parsed["confidence"],
                "tools_called": tools_called,
                "retrieved_chunks": retrieved_chunks,
                "policy_sources": parsed["policy_sources"],
                "escalated": parsed["escalated"] == "Yes",
                "guardrail_triggered": guardrail_triggered,
                "draft_reply": parsed["draft_reply"],
                "hit_safety_cap": False,
                "latency_ms": latency_ms,
            }
            log_triage_request(record)
            return record

        # Execute every requested tool call in this round
        tool_response_parts: list[types.Part] = []
        for fn_call in response.function_calls:
            fn_name = fn_call.name
            fn_args = dict(fn_call.args or {})
            tools_called.append(fn_name)
            if fn_name == "escalate_to_human":
                escalated_by_tool = True

            if fn_name == "search_policy_docs":
                if forced_top_k is not None:
                    fn_args["top_k"] = forced_top_k
                print(f"[Round {round_num} Tool Call] {fn_name}({json.dumps(fn_args)})")
                if policy_kb is None:
                    result = {"error": "Policy knowledge base is not initialized."}
                else:
                    result = policy_kb.search_policy_docs(**fn_args)
                    retrieved_chunks.extend(
                        item["chunk_id"] for item in result.get("results", [])
                    )
            else:
                print(f"[Round {round_num} Tool Call] {fn_name}({json.dumps(fn_args)})")
                tool_fn = TRIAGE_TOOL_REGISTRY.get(fn_name)
                if tool_fn is None:
                    result = {"error": f"Unknown tool '{fn_name}'"}
                else:
                    result = tool_fn(**fn_args)

            print(f"[Round {round_num} Tool Result] {json.dumps(result)}")
            tool_response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response=result,
                )
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    # Safety cap reached
    warning_msg = (
        f"[WARNING] Safety cap reached for ticket {ticket_id} "
        f"(max_rounds={max_rounds}). Stopping tool-calling loop."
    )
    print(f"\n{warning_msg}", file=sys.stderr)
    return {
        "ticket_id": ticket_id,
        "category": "escalated",
        "tools_called": tools_called,
        "escalated": True,
        "draft_reply": (
            "Your request requires manual review by our support team. "
            "We have escalated your ticket and will follow up shortly."
        ),
        "hit_safety_cap": True,
    }


def test_safety_cap(client: genai.Client) -> None:
    """Verify the safety cap stops a deliberately confusing multi-step ticket."""
    confusing_ticket = {
        "ticket_id": "T-CAP-TEST",
        "customer_email": "alice@example.com",
        "order_id": "A123",
        "subject": "Confusing multi-part refund, bug, and order lookup",
        "body": (
            "Check my customer profile for alice@example.com, check order A123, "
            "check order D101, check refund eligibility for both, classify this bug "
            "and billing issue, and escalate if anything is unclear."
        ),
    }
    print("\n--- Testing Safety Cap (max_rounds=1) ---")
    result = triage_ticket(client, confusing_ticket, max_rounds=1)
    assert result["hit_safety_cap"] is True, "Expected safety cap to trigger!"
    print("[PASS] Safety cap triggered cleanly and prevented infinite looping.")


def compare_top_k(
    client: genai.Client,
    policy_kb: PolicyKnowledgeBase,
    tickets: list[dict[str, Any]],
) -> None:
    """Stretch goal: compare top_k=1 vs top_k=3 on 3 tricky policy tickets."""
    target_ids = {"T-102", "T-106", "T-112"}
    tricky = [t for t in tickets if t["ticket_id"] in target_ids]
    print("\n" + "=" * 72)
    print("TOP-K SENSITIVITY TEST (top_k=1 vs top_k=3)")
    print("=" * 72)
    for ticket in tricky:
        res_k1 = triage_ticket(client, ticket, policy_kb=policy_kb, forced_top_k=1)
        res_k3 = triage_ticket(client, ticket, policy_kb=policy_kb, forced_top_k=3)
        print(f"\n--- Comparison for {ticket['ticket_id']} ---")
        print(f"top_k=1 chunks: {res_k1['retrieved_chunks']}")
        print(f"top_k=1 sources: {res_k1['policy_sources']}")
        print(f"top_k=3 chunks: {res_k3['retrieved_chunks']}")
        print(f"top_k=3 sources: {res_k3['policy_sources']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TicketPilot Support Ticket Triage Agent")
    parser.add_argument(
        "--tickets",
        default="tickets.json",
        help="Path to the JSON file of support tickets (default: tickets.json)",
    )
    parser.add_argument(
        "--ticket",
        default=None,
        help="Optional single ticket ID to process (e.g. T-109)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of tickets to process",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=5,
        help="Maximum tool-calling rounds per ticket (default: 5)",
    )
    parser.add_argument(
        "--test-cap",
        action="store_true",
        help="Run the safety cap verification test",
    )
    parser.add_argument(
        "--compare-topk",
        action="store_true",
        help="Stretch goal: compare top_k=1 vs top_k=3 on 3 tricky tickets",
    )
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        print("Error: GEMINI_API_KEY is not set in .env.", file=sys.stderr)
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    if args.test_cap:
        test_safety_cap(client)
        return

    policy_kb = PolicyKnowledgeBase(client)

    tickets_path = Path(args.tickets)
    tickets: list[dict[str, Any]] = json.loads(tickets_path.read_text(encoding="utf-8"))

    if args.compare_topk:
        compare_top_k(client, policy_kb, tickets)
        return

    if args.ticket is not None:
        tickets = [t for t in tickets if t["ticket_id"] == args.ticket]
    if args.limit is not None:
        tickets = tickets[: args.limit]

    results = [
        triage_ticket(client, t, policy_kb=policy_kb, max_rounds=args.max_rounds)
        for t in tickets
    ]

    # Print final summary
    multi_tool_count = sum(1 for r in results if len(set(r["tools_called"])) >= 2)
    rag_used_count = sum(1 for r in results if "search_policy_docs" in r["tools_called"])
    escalated_count = sum(1 for r in results if r["escalated"])
    cap_hits = sum(1 for r in results if r["hit_safety_cap"])

    print("\n" + "=" * 72)
    print("TRIAGE SUMMARY")
    print("=" * 72)
    print(f"Total tickets processed:      {len(results)}")
    print(f"Tickets using 2+ tools:       {multi_tool_count}")
    print(f"Tickets using policy RAG:     {rag_used_count}")
    print(f"Escalated to human (stretch): {escalated_count}")
    print(f"Safety cap hits:              {cap_hits}")


if __name__ == "__main__":
    main()
