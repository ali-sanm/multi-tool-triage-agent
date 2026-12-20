"""
Week 4: Evaluation Harness for TicketPilot Triage Agent

Runs eval_tickets.json through the FastAPI POST /triage endpoint (using TestClient
so it exercises the real HTTP + validation + agent + RAG + guardrail code path),
checks category accuracy, policy retrieval, escalation guardrails, and prints a
PASS/FAIL summary with overall accuracy.
"""

import json
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from api import app


def check_validation_guardrail(client: TestClient) -> bool:
    """Verify that an empty subject/body returns a clean 422 validation error."""
    resp = client.post(
        "/triage",
        json={"subject": "   ", "body": "", "customer_email": "test@example.com"},
    )
    ok = resp.status_code == 422 and "detail" in resp.json()
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] Validation Check (empty subject/body -> HTTP {resp.status_code})")
    return ok


def evaluate_ticket(client: TestClient, item: dict[str, Any]) -> dict[str, Any]:
    """Send one eval ticket to POST /triage and compare against expectations."""
    payload = {
        "ticket_id": item["ticket_id"],
        "customer_email": item["customer_email"],
        "order_id": item.get("order_id"),
        "subject": item["subject"],
        "body": item["body"],
    }
    resp = client.post("/triage", json=payload)
    if resp.status_code != 200:
        return {
            "ticket_id": item["ticket_id"],
            "passed": False,
            "reason": f"HTTP {resp.status_code}: {resp.text}",
        }

    data = resp.json()
    failures: list[str] = []

    expected_cat = item.get("expected_category")
    if expected_cat is not None and data.get("category") != expected_cat:
        failures.append(
            f"category={data.get('category')!r} (expected {expected_cat!r})"
        )

    expected_topic = item.get("expected_policy_topic")
    if expected_topic is not None:
        retrieved = " ".join(data.get("retrieved_chunks", []))
        sources = str(data.get("policy_sources", ""))
        if expected_topic not in retrieved and expected_topic not in sources:
            failures.append(
                f"missing policy topic {expected_topic!r} "
                f"(retrieved={data.get('retrieved_chunks')})"
            )

    expected_esc = item.get("expected_escalated")
    if expected_esc is not None and data.get("escalated") != expected_esc:
        failures.append(
            f"escalated={data.get('escalated')} (expected {expected_esc})"
        )

    return {
        "ticket_id": item["ticket_id"],
        "passed": len(failures) == 0,
        "category": data.get("category"),
        "escalated": data.get("escalated"),
        "tools_called": data.get("tools_called"),
        "reason": "; ".join(failures) if failures else "OK",
    }


def main() -> None:
    eval_path = Path("eval_tickets.json")
    eval_items: list[dict[str, Any]] = json.loads(
        eval_path.read_text(encoding="utf-8")
    )

    client = TestClient(app)

    print("=" * 72)
    print("TICKETPILOT EVALUATION SUITE")
    print("=" * 72)

    val_ok = check_validation_guardrail(client)

    results = [evaluate_ticket(client, item) for item in eval_items]
    passed_count = sum(1 for r in results if r["passed"])
    total_count = len(results)
    accuracy = (passed_count / total_count * 100.0) if total_count else 0.0

    print("\n--- Per-Ticket Results ---")
    for r in results:
        tag = "PASS" if r["passed"] else "FAIL"
        print(
            f"[{tag}] {r['ticket_id']} | cat={r.get('category')} | "
            f"esc={r.get('escalated')} | {r['reason']}"
        )

    print("\n" + "=" * 72)
    print(f"Validation Guardrail: {'PASS' if val_ok else 'FAIL'}")
    print(f"Eval Passed:          {passed_count}/{total_count}")
    print(f"Overall Accuracy:     {accuracy:.1f}%")
    print("=" * 72)

    if not val_ok or passed_count < total_count:
        sys.exit(1)


if __name__ == "__main__":
    main()
