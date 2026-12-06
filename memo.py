"""The decision memo: the LLM writes the words, code checks every number and the verdict.

    memo = write_memo(case, llm)   # -> MemoResult(text, checked, problems, fallback)

The checker (the PolicyLens idea, applied to a memo):
  1. the first line must state the code's verdict exactly;
  2. every number in the memo must appear in the facts we gave the model (formatted exactly as given).
If the draft fails, the model redrafts once with the problems listed. If it fails again, a memo written by
code is used instead and the case is flagged. A memo is never shown with an unchecked number in it.
"""

import re
from dataclasses import dataclass, field

import policy

PROMPT = """Write a short credit decision memo for a loan officer at an Indian NBFC.

Use ONLY the facts below. Write every number EXACTLY as it appears in the facts (same rupee format,
same percentages). Do not calculate anything new and do not add numbers that are not in the facts.

Format:
Line 1 exactly: "Verdict: {verdict}"
Then 3-6 short bullet points: what was checked and what it showed, in plain words.
Then one line starting "Next step:" saying what the officer should do.

FACTS:
{facts}"""


@dataclass
class MemoResult:
    text: str
    checked: bool
    problems: list[str] = field(default_factory=list)
    fallback: bool = False
    drafts: int = 0


def rupees(x: float) -> str:
    """Indian grouping: 1234567 -> 'Rs 12,34,567'."""
    s = f"{round(x):d}"
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        s = ",".join(([head] if head else []) + groups + [tail])
    return f"Rs {s}"


def facts_block(case: dict) -> str:
    """The facts the model may use, pre-formatted, so it never has to compute or reformat a number."""
    d, f, t = case["decision"], case["facts"], case["terms"]
    lines = [f"Applicant ID: {case['applicant_id']}",
             f"Requested loan: {rupees(t['amount'])} over {t['tenure']} months at {t['rate']}% a year",
             f"Verdict (decided by the credit policy in code): {d['verdict']}",
             f"Deciding rule: {d['rule']}: {d['reason']}"]
    if f.get("cibil") is not None:
        lines.append(f"CIBIL score: {f['cibil']} (minimum {policy.MIN_CIBIL})")
    if f.get("bureau_error"):
        lines.append(f"Credit bureau: {f['bureau_error']}")
    if f.get("income_verified") is not None:
        lines.append(f"Income verified from salary slip and bank statement: {'yes' if f['income_verified'] else 'no'}")
    if f.get("verified_income"):
        lines.append(f"Verified monthly income: {rupees(f['verified_income'])}")
    if f.get("income_stable") is not None:
        lines.append(f"Income stable: {'yes' if f['income_stable'] else 'no'}"
                     + (f" ({f['stability_reason']})" if f.get("stability_reason") else ""))
    if f.get("existing_emis") is not None:
        lines.append(f"Existing EMIs: {rupees(f['existing_emis'])} a month")
    if f.get("new_emi") is not None:
        lines.append(f"New EMI: {rupees(f['new_emi'])} a month")
    if f.get("dti") is not None:
        lines.append(f"Debt-to-income: {f['dti']:.1%} (maximum {policy.MAX_DTI:.0%})")
    if f.get("late_emis") is not None:
        lines.append(f"Late EMIs in the last 6 months: {f['late_emis']} (limit {policy.MAX_LATE_EMIS})")
    if d.get("needs_approval"):
        lines.append(f"Needs credit-manager approval: yes (loans of {rupees(policy.APPROVAL_LIMIT)} or more)")
    return "\n".join(lines)


NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(text: str) -> set[str]:
    """Numbers as written, commas removed, trailing .0 dropped: 'Rs 4,00,000' -> '400000', '40.6%' -> '40.6'."""
    out = set()
    for n in NUM.findall(text):
        v = n.replace(",", "")
        out.add(v[:-2] if v.endswith(".0") else v)
    return out


def check_memo(text: str, case: dict) -> list[str]:
    problems = []
    first = text.strip().splitlines()[0].strip().strip("*") if text.strip() else ""
    want = f"Verdict: {case['decision']['verdict']}"
    if first != want:
        problems.append(f'first line must be exactly "{want}", got "{first[:60]}"')
    allowed = numbers(facts_block(case)) | {"1", "2", "3", "4", "5", "6"}     # bullet numbering, "3 months"
    extra = sorted(numbers(text) - allowed)
    if extra:
        problems.append(f"numbers not in the facts: {', '.join(extra)}")
    return problems


def fallback_memo(case: dict) -> str:
    """Written by code when the model's drafts fail the checker: plain, but every number is right."""
    d = case["decision"]
    body = "\n".join(f"- {line}" for line in facts_block(case).splitlines()[1:] if not line.startswith("Verdict"))
    nxt = {"Eligible": "Send to the credit manager for approval." if d.get("needs_approval") else "Proceed to sanction.",
           "Not eligible": "Inform the applicant of the decision.",
           "Refer to officer": "Review the flagged rule and decide.",
           "Can't decide yet": "Collect what is missing, then run the check again."}[d["verdict"]]
    return f"Verdict: {d['verdict']}\n{body}\nNext step: {nxt}"


def write_memo(case: dict, llm, redrafts: int = 1) -> MemoResult:
    prompt = PROMPT.format(verdict=case["decision"]["verdict"], facts=facts_block(case))
    problems: list[str] = []
    for i in range(redrafts + 1):
        text = llm(prompt if not problems else
                   f"{prompt}\n\nYour previous draft was rejected: {'; '.join(problems)}. Rewrite it.")
        problems = check_memo(text, case)
        if not problems:
            return MemoResult(text.strip(), True, [], False, i + 1)
    return MemoResult(fallback_memo(case), True, problems, True, redrafts + 1)
