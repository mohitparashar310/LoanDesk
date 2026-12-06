"""End-to-end evaluation of the pipeline with the REAL model (extraction + memo).

    uv run eval_pipeline.py --split dev --sleep 2
    uv run eval_pipeline.py --split test --sleep 2      # held out: once, at the end

Metrics (design doc, section 8): verdict accuracy, rule accuracy, approval routing, data minimisation
(no document read when CIBIL fails, the bureau is down or the terms are invalid), memo checked without
fallback, and cost (LLM calls per application). Results: eval_runs/pipeline_<split>.json
"""

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

import ledger_server
from data.applicants import APPLICANTS
from llm import Counted, groq_json, groq_text
from pipeline import Pipeline

DOCS = Path(__file__).parent / "docs"
NO_DOCS_RULES = {"P1", "BUREAU", "P5"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()
    load_dotenv()
    j, t = Counted(groq_json()), Counted(groq_text())
    rows = []
    for a in [x for x in APPLICANTS if x["split"] == args.split]:
        ledger_server.VERIFIED.clear()
        j0, t0 = j.calls, t.calls
        p = Pipeline(j, t)
        start = time.time()
        out = p.start(a["id"], DOCS / f"{a['id']}_salary_slip.pdf", DOCS / f"{a['id']}_bank_statement.pdf",
                      a["terms"]["amount"], a["terms"]["rate"], a["terms"]["tenure"])
        d, exp = out["decision"], a["expected"]
        row = {"id": a["id"], "verdict_ok": d["verdict"] == exp["verdict"], "rule_ok": d["rule"] == exp["rule"],
               "approval_ok": bool(out["waiting_for_approval"]) == (exp["rule"] == "P6"),
               "minimised": (j.calls - j0 == 0) if exp["rule"] in NO_DOCS_RULES else None,
               "memo_ok": not out["memo"]["fallback"], "llm_calls": (j.calls - j0) + (t.calls - t0),
               "seconds": round(time.time() - start, 1), "got": f"{d['verdict']} ({d['rule']})"}
        rows.append(row)
        flag = "" if row["verdict_ok"] and row["rule_ok"] else f"   <-- expected {exp['verdict']} ({exp['rule']})"
        print(f"{a['id']}: {row['got']}  calls={row['llm_calls']}  {row['seconds']}s  memo_ok={row['memo_ok']}{flag}")
        time.sleep(args.sleep)

    def rate(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return sum(vals) / len(vals) if vals else None
    summary = {k: rate(k) for k in ("verdict_ok", "rule_ok", "approval_ok", "minimised", "memo_ok")}
    summary["avg_llm_calls"] = sum(r["llm_calls"] for r in rows) / len(rows)
    summary["avg_seconds"] = sum(r["seconds"] for r in rows) / len(rows)
    print("\n" + "  ".join(f"{k}={v:.2f}" for k, v in summary.items() if v is not None))
    Path("eval_runs").mkdir(exist_ok=True)
    Path(f"eval_runs/pipeline_{args.split}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
