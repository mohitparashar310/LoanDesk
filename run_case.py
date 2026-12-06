"""Run ONE synthetic application end to end with the real model, and approve it if it pauses.

    uv run run_case.py LD-03
    uv run run_case.py LD-13          # the slip with an injected note
"""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from data.applicants import BY_ID
from llm import Counted, groq_json, groq_text
from pipeline import Pipeline

DOCS = Path(__file__).parent / "docs"

if __name__ == "__main__":
    load_dotenv()
    aid = sys.argv[1] if len(sys.argv) > 1 else "LD-03"
    a, j, t = BY_ID[aid], Counted(groq_json()), Counted(groq_text())
    p = Pipeline(j, t)
    out = p.start(aid, DOCS / f"{aid}_salary_slip.pdf", DOCS / f"{aid}_bank_statement.pdf", **{
        "amount": a["terms"]["amount"], "rate": a["terms"]["rate"], "tenure": a["terms"]["tenure"]})
    d = out["decision"]
    print(f"{aid}  verdict: {d['verdict']}  (rule {d['rule']})   expected: {a['expected']['verdict']} ({a['expected']['rule']})")
    print(f"tools called: {p.ledger.calls}")
    print(f"LLM calls: {j.calls} extraction + {t.calls} memo   memo checked: {not out['memo']['fallback']} "
          f"(drafts: {out['memo']['drafts']})\n")
    print(out["memo"]["text"])
    if out["waiting_for_approval"]:
        print("\n-- paused for a credit manager --")
        ok = input("Approve? (y/n): ").strip().lower() == "y"
        reason = "" if ok else input("Reason: ")
        out = p.decide(out["thread_id"], ok, input("Manager ID: ").strip() or "CM-01", reason)
        print(json.dumps(out["approval"]))
