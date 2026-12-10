"""Draft the customer reply: quote summary plus technical queries (TQs) for every REVIEW item.

Uses Claude when an ANTHROPIC_API_KEY is configured; otherwise a deterministic template, so the
demo works offline. The model only rewrites what the pipeline found - it is given the checks and
prices and told not to add requirements or numbers of its own.
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

MODEL = "claude-opus-5-5"
DAILY_LIMIT = int(os.environ.get("AEROQUOTE_DAILY_CLAUDE_LIMIT", "40"))
_COUNTER = Path(os.environ.get("AEROQUOTE_COUNTER", Path(__file__).resolve().parents[1] / "results" / ".claude_calls.json"))


def _take_quota() -> bool:
    """Public demo guard: at most DAILY_LIMIT Claude calls per day, then the offline template."""
    today = date.today().isoformat()
    try:
        data = json.loads(_COUNTER.read_text())
    except Exception:
        data = {}
    n = data.get(today, 0)
    if n >= DAILY_LIMIT:
        return False
    _COUNTER.parent.mkdir(parents=True, exist_ok=True)
    _COUNTER.write_text(json.dumps({today: n + 1}))
    return True


def claude_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def template_reply(result: dict, customer: str, part_no: str, rev: str) -> str:
    tqs = [c for c in result["checks"] if c["status"] != "OK"]
    lines = [f"Dear {customer} purchasing team,", "",
             f"Thank you for the RFQ for {part_no} rev {rev}. Our review outcome: {result['decision'].lower()}.", ""]
    if result["decision"] != "NO-BID":
        lines.append("Indicative pricing (subject to the queries below):")
        for l in result["quote"]["lines"]:
            lines.append(f"  - {l['qty']} off: £{l['unit_gbp']:,.2f} each (£{l['total_gbp']:,.2f} total)")
        lines.append("")
    if tqs:
        lines.append("Technical queries:")
        for i, c in enumerate(tqs, 1):
            lines.append(f"  TQ{i}. {c['area']} - {c['item']}: {c['reason']}.")
        lines.append("")
    lines += ["Compliance we will supply: " + "; ".join(result["obligations"]) + ".", "",
              "Kind regards,", "Estimating, Midland Aerospace (demo)"]
    return "\n".join(lines)


def draft_reply(result: dict, customer: str, part_no: str, rev: str) -> tuple[str, str]:
    """Returns (text, engine) where engine is 'claude' or 'template'."""
    fallback = template_reply(result, customer, part_no, rev)
    if not claude_available() or not _take_quota():
        return fallback, "template"
    try:
        import anthropic

        ctx = {"customer": customer, "part_no": part_no, "rev": rev, "decision": result["decision"],
               "checks": result["checks"], "obligations": result["obligations"],
               "price_lines": [{k: round(v, 2) if isinstance(v, float) else v for k, v in l.items()}
                               for l in result["quote"]["lines"]]}
        msg = anthropic.Anthropic().messages.create(
            model=MODEL, max_tokens=900,
            system=("You are an aerospace estimator writing a concise, professional RFQ reply email. "
                    "Use only the facts in the JSON. Number each technical query (TQ1, TQ2...) and for each "
                    "propose a concrete option for the customer (e.g. relax tolerance, alternative finish). "
                    "Write plain text with no markdown. Do not invent prices, specs or capabilities. Sign off as 'Estimating, Midland Aerospace (demo)'."),
            messages=[{"role": "user", "content": json.dumps(ctx, default=str)}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
        return (text or fallback), ("claude" if text else "template")
    except Exception:
        return fallback, "template"
