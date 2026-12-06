"""loan-ledger MCP server for LoanDesk: the Day 26 server plus check_eligibility, what_if and
record_verified_income. The credit policy comes from policy.py, so every app gets the SAME verdict.

    uv run mcp dev ledger_server.py      # try it in the MCP Inspector
    uv run ledger_server.py              # stdio, for Claude Desktop

Who may call what (enforced by the HOST's tool allowlist, see CHAT_TOOLS):
  - read tools (get_cibil, get_income, calc_dti, check_eligibility, what_if): pipeline and chat agent
  - record_verified_income (a WRITE): the pipeline only, after verify_income() checked the documents.
    The chat agent is never given this tool, so the model can't put an income into the ledger.
"""

import json
import time

from mcp.server import MCPServer

import policy
from data.applicants import BY_ID
from policy import Facts, Terms

mcp = MCPServer("loan-ledger", instructions=(
    "Loan eligibility data and policy for an NBFC. Call check_eligibility for a verdict: it applies the credit "
    "policy in code. Use what_if for 'how much could they borrow' questions. Never compute EMIs or verdicts yourself."))

VERIFIED: dict[str, dict] = {}     # applicant ID -> verified income record (in memory for the demo)
CHAT_TOOLS = ["get_cibil", "get_income", "calc_dti", "check_eligibility", "what_if"]   # no write tool


def _applicant(applicant_id: str) -> dict | None:
    return BY_ID.get(applicant_id)


def _cibil(a: dict) -> int:
    if a["cibil"] == "TIMEOUT":
        raise TimeoutError("credit bureau did not respond in 10 s")
    return a["cibil"]


def _late(a: dict) -> int:
    return sum(not r["paid_on_time"] for r in a["repayments"])


def facts_for(applicant_id: str, terms: Terms | None = None) -> Facts:
    """Assemble the facts in policy order, stopping where policy stops (data minimisation)."""
    a, f = _applicant(applicant_id), Facts()
    try:
        f.cibil = _cibil(a)
    except TimeoutError as e:
        f.bureau_error = str(e)
        return f
    if f.cibil < policy.MIN_CIBIL:
        return f
    v = VERIFIED.get(applicant_id)
    if v is None:
        return f                                         # income not checked yet
    f.income_verified, f.verified_income = v["income_verified"], v["monthly_income"]
    f.income_stable, f.stability_reason = v["income_stable"], v["stability_reason"]
    if not f.income_verified or f.income_stable is False:
        return f
    f.existing_emis = a["existing_emis"]
    if terms and policy.terms_problem(terms) is None:
        f.new_emi = policy.emi(terms.amount, terms.rate, terms.tenure)
        f.dti = round((f.existing_emis + f.new_emi) / f.verified_income, 4)
    f.late_emis = _late(a)
    return f


# --- Read tools: pipeline and chat agent ----------------------------------------------------------------
@mcp.tool()
def get_cibil(applicant_id: str) -> dict:
    """Get the applicant's CIBIL credit score (300-900). applicant_id looks like 'LD-01'."""
    a = _applicant(applicant_id)
    if a is None:
        return {"error": f"No applicant with ID {applicant_id}."}
    try:
        return {"applicant_id": applicant_id, "cibil_score": _cibil(a)}
    except TimeoutError as e:
        return {"error": f"TimeoutError: {e}"}


@mcp.tool()
def get_income(applicant_id: str) -> dict:
    """Get the applicant's verified monthly income and existing EMIs. Only for CIBIL 700 or more, and only
    once the pipeline has verified the income from the salary slip and bank statement."""
    a = _applicant(applicant_id)
    if a is None:
        return {"error": f"No applicant with ID {applicant_id}."}
    if not isinstance(a["cibil"], int) or a["cibil"] < policy.MIN_CIBIL:
        return {"error": f"Refused (data minimisation): income is released only for CIBIL >= {policy.MIN_CIBIL}."}
    v = VERIFIED.get(applicant_id)
    if v is None:
        return {"error": "Income not verified yet: run the document check first."}
    return {"applicant_id": applicant_id, "income_verified": v["income_verified"], "monthly_income": v["monthly_income"],
            "income_stable": v["income_stable"], "existing_emis": a["existing_emis"]}


@mcp.tool()
def calc_dti(applicant_id: str, loan_amount: float, annual_rate_pct: float, tenure_months: int) -> dict:
    """The new loan's EMI and the debt-to-income ratio, from the applicant's verified income and existing EMIs."""
    if _applicant(applicant_id) is None:
        return {"error": f"No applicant with ID {applicant_id}."}
    t = Terms(loan_amount, annual_rate_pct, tenure_months)
    if (p := policy.terms_problem(t)):
        return {"error": f"Loan terms out of range: {p}."}
    f = facts_for(applicant_id, t)
    if f.dti is None:
        return {"error": "DTI needs a CIBIL of 700+ and verified, stable income first."}
    return {"applicant_id": applicant_id, "new_emi": round(f.new_emi), "total_emis": round(f.existing_emis + f.new_emi),
            "monthly_income": f.verified_income, "dti": f.dti}


@mcp.tool()
def check_eligibility(applicant_id: str, loan_amount: float, annual_rate_pct: float, tenure_months: int) -> dict:
    """The verdict under the credit policy (computed in code): Eligible, Not eligible, Refer to officer or
    Can't decide yet, with the rule that decided it and the facts used."""
    if _applicant(applicant_id) is None:
        return {"error": f"No applicant with ID {applicant_id}."}
    t = Terms(loan_amount, annual_rate_pct, tenure_months)
    f = facts_for(applicant_id, t)
    d = policy.decide(f, t)
    return {"applicant_id": applicant_id, "verdict": d.verdict, "rule": d.rule, "reason": d.reason,
            "needs_approval": d.needs_approval, "facts": {k: v for k, v in vars(f).items() if v is not None}}


@mcp.tool()
def what_if(applicant_id: str, annual_rate_pct: float, tenure_months: int | None = None,
            loan_amount: float | None = None) -> dict:
    """Give tenure_months to get the LARGEST loan amount that keeps DTI within policy, or give loan_amount to get
    the SHORTEST tenure that does. Computed in code from verified income."""
    f = facts_for(applicant_id)
    if f.verified_income is None or not f.income_verified or f.income_stable is False:
        return {"error": "Needs a CIBIL of 700+ and verified, stable income first."}
    income, existing = f.verified_income, f.existing_emis
    if tenure_months is not None and loan_amount is None:
        amt = policy.max_amount(income, existing, annual_rate_pct, tenure_months)
        return {"applicant_id": applicant_id, "max_loan_amount": amt, "tenure_months": tenure_months,
                "emi": round(policy.emi(amt, annual_rate_pct, tenure_months)) if amt else 0,
                "dti_at_max": round((existing + policy.emi(amt, annual_rate_pct, tenure_months)) / income, 4) if amt else None}
    if loan_amount is not None and tenure_months is None:
        n = policy.min_tenure(income, existing, loan_amount, annual_rate_pct)
        if n is None:
            return {"applicant_id": applicant_id, "error": "No tenure up to 60 months keeps DTI within policy."}
        return {"applicant_id": applicant_id, "loan_amount": loan_amount, "min_tenure_months": n,
                "emi": round(policy.emi(loan_amount, annual_rate_pct, n))}
    return {"error": "Give exactly one of tenure_months or loan_amount."}


# --- Write tool: the pipeline only ----------------------------------------------------------------------
@mcp.tool()
def record_verified_income(applicant_id: str, monthly_income: float, income_verified: bool, income_stable: bool | None,
                           stability_reason: str | None, evidence: str) -> dict:
    """PIPELINE ONLY. Store the result of the document check (salary slip vs bank statement)."""
    if _applicant(applicant_id) is None:
        return {"error": f"No applicant with ID {applicant_id}."}
    VERIFIED[applicant_id] = {"monthly_income": monthly_income, "income_verified": income_verified,
                              "income_stable": income_stable, "stability_reason": stability_reason,
                              "evidence": evidence, "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return {"applicant_id": applicant_id, "stored": True}


# --- Resource: the app attaches it --------------------------------------------------------------------
@mcp.resource("ledger://{applicant_id}/repayments", mime_type="application/json")
def repayments(applicant_id: str) -> str:
    """The applicant's last 6 EMIs with on-time flags."""
    a = _applicant(applicant_id)
    return json.dumps(a["repayments"] if a else [])


if __name__ == "__main__":
    mcp.run()
