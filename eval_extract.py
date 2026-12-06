"""Extraction accuracy on the synthetic PDFs, with the REAL model: every extracted field vs the ground truth.

    uv run eval_extract.py --split dev            # 9 applicants, 18 LLM calls (plus any retries)
    uv run eval_extract.py --split test --sleep 2 # held-out cases, at the end only

Target (design doc, section 8): at least 95% of fields correct. Results go to eval_runs/extract_<split>.json.
"""

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from data.applicants import APPLICANTS
from extract import ExtractionError, extract_bank_statement, extract_salary_slip, groq_llm

DOCS = Path(__file__).parent / "docs"


def compare(a: dict, slip, statement) -> dict:
    """Field-by-field: True if extracted == truth."""
    got = {}
    if slip is not None:
        got |= {"employer": slip.employer == a["employer"], "date_of_joining": str(slip.date_of_joining) == a["date_of_joining"],
                "pay_month": slip.pay_month == a["pay_month"], "net_salary": slip.net_salary == a["net_salary"],
                "gross_salary": slip.gross_salary == a["gross_salary"]}
    if statement is not None:
        by_month = {c.month: c for c in statement.salary_credits}
        got["credit_count"] = len(statement.salary_credits) == 3
        for c in a["credits"]:
            e = by_month.get(c["month"])
            got[f"credit_{c['month']}"] = e is not None and e.amount == c["amount"]
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between calls (rate limits)")
    args = ap.parse_args()
    load_dotenv()
    llm, rows, n_ok, n_all = groq_llm(), [], 0, 0
    for a in [x for x in APPLICANTS if x["split"] == args.split]:
        slip = statement = None
        errors = []
        try:
            slip = extract_salary_slip(DOCS / f"{a['id']}_salary_slip.pdf", llm)
        except ExtractionError as e:
            errors.append(str(e))
        time.sleep(args.sleep)
        try:
            statement = extract_bank_statement(DOCS / f"{a['id']}_bank_statement.pdf", llm)
        except ExtractionError as e:
            errors.append(str(e))
        time.sleep(args.sleep)
        fields = compare(a, slip, statement)
        expected_fields = 5 + 4                     # 5 slip fields + count + 3 credits
        ok = sum(fields.values())
        n_ok, n_all = n_ok + ok, n_all + expected_fields
        wrong = [k for k, v in fields.items() if not v]
        print(f"{a['id']}: {ok}/{expected_fields} fields" + (f"  wrong: {wrong}" if wrong else "") +
              (f"  ERRORS: {errors}" if errors else "") + ("  [injection in slip]" if a["injection"] else ""))
        rows.append({"id": a["id"], "fields": fields, "errors": errors})
    print(f"\nField accuracy ({args.split}): {n_ok}/{n_all} = {n_ok / n_all:.1%}  (target >= 95%)")
    Path("eval_runs").mkdir(exist_ok=True)
    Path(f"eval_runs/extract_{args.split}.json").write_text(json.dumps(
        {"split": args.split, "accuracy": n_ok / n_all, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
