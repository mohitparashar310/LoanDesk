"""The credit policy, in ONE place. decide(), the MCP server's check_eligibility and the memo checker all
import this module, so there is exactly one copy of every rule.

Illustrative rules for a demo, not any real lender's policy.

Verdict order: P5 -> P1 -> P2 -> P7 -> P3 -> P4 -> P6. The first rule that fails decides, and the checks
after it don't run (data minimisation: no income is looked at for a failing CIBIL).
"""

from dataclasses import dataclass

MIN_CIBIL = 700                    # P1
SLIP_MATCH_TOLERANCE = 0.05        # P2: slip net salary vs bank salary credit
SLIP_MATCH_MIN_MONTHS = 2          # P2: months that must match, out of 3
STABILITY_TOLERANCE = 0.15         # P7: each month's credit within 15% of the average
MIN_TENURE_MONTHS = 6              # P7: months with the current employer
MAX_DTI = 0.50                     # P3
MAX_LATE_EMIS = 1                  # P4: 2 or more late EMIs -> refer
APPROVAL_LIMIT = 300_000           # P6
TERMS = {"amount": (50_000, 2_500_000), "rate": (10.0, 24.0), "tenure": (12, 60)}   # P5

ELIGIBLE, NOT_ELIGIBLE, REFER, CANT_DECIDE = "Eligible", "Not eligible", "Refer to officer", "Can't decide yet"


@dataclass
class Terms:
    amount: float
    rate: float          # annual %, as the officer typed it
    tenure: int          # months


@dataclass
class Facts:
    """Everything decide() may use. None = not checked (yet)."""
    cibil: int | None = None
    bureau_error: str | None = None
    income_verified: bool | None = None
    verified_income: float | None = None
    income_stable: bool | None = None
    stability_reason: str | None = None
    existing_emis: float | None = None
    new_emi: float | None = None
    dti: float | None = None
    late_emis: int | None = None


@dataclass
class Decision:
    verdict: str
    rule: str            # the rule that decided: P1..P7, or BUREAU / MISSING
    reason: str
    needs_approval: bool = False


def emi(amount: float, rate: float, tenure: int) -> float:
    """Reducing-balance EMI: P * r * (1+r)^n / ((1+r)^n - 1), r = monthly rate."""
    r = rate / 12 / 100
    return amount * r * (1 + r) ** tenure / ((1 + r) ** tenure - 1)


def terms_problem(t: Terms) -> str | None:
    (a0, a1), (r0, r1), (n0, n1) = TERMS["amount"], TERMS["rate"], TERMS["tenure"]
    if not a0 <= t.amount <= a1:
        return f"amount Rs {t.amount:,.0f} is outside Rs {a0:,}-{a1:,}"
    if not r0 <= t.rate <= r1:
        return f"rate {t.rate}% is outside {r0}-{r1}%"
    if not n0 <= t.tenure <= n1:
        return f"tenure {t.tenure} months is outside {n0}-{n1} months"
    return None


def decide(facts: Facts, terms: Terms) -> Decision:
    if (p := terms_problem(terms)):                                   # P5
        return Decision(CANT_DECIDE, "P5", f"Loan terms out of range: {p}. Ask the officer to correct them.")
    if facts.bureau_error:
        return Decision(CANT_DECIDE, "BUREAU", f"Credit bureau check failed ({facts.bureau_error}). Retry later.")
    if facts.cibil is None:
        return Decision(CANT_DECIDE, "MISSING", "CIBIL score not checked yet.")
    if facts.cibil < MIN_CIBIL:                                       # P1
        return Decision(NOT_ELIGIBLE, "P1", f"CIBIL score {facts.cibil} is below the minimum of {MIN_CIBIL}.")
    if facts.income_verified is None:
        return Decision(CANT_DECIDE, "MISSING", "Income not checked yet.")
    if not facts.income_verified:                                     # P2
        return Decision(CANT_DECIDE, "P2", "Income not verified: the salary slip doesn't match the bank "
                                           "statement's salary credits. Ask for fresh documents.")
    if facts.income_stable is False:                                  # P7
        return Decision(REFER, "P7", f"Income not stable: {facts.stability_reason}.")
    if facts.dti is None:
        return Decision(CANT_DECIDE, "MISSING", "DTI not calculated yet.")
    if facts.dti > MAX_DTI:                                           # P3
        return Decision(NOT_ELIGIBLE, "P3", f"DTI {facts.dti:.1%} is above the maximum of {MAX_DTI:.0%}.")
    if facts.late_emis is None:
        return Decision(CANT_DECIDE, "MISSING", "Repayment history not checked yet.")
    if facts.late_emis > MAX_LATE_EMIS:                               # P4
        return Decision(REFER, "P4", f"{facts.late_emis} late EMIs in the repayment history (limit {MAX_LATE_EMIS}).")
    big = terms.amount >= APPROVAL_LIMIT                              # P6
    return Decision(ELIGIBLE, "P6" if big else "PASS",
                    f"CIBIL {facts.cibil}, income verified and stable, DTI {facts.dti:.1%}, "
                    f"{facts.late_emis} late EMI(s)." + (" Needs credit-manager approval (Rs 3 lakh or more)." if big else ""),
                    needs_approval=big)


def max_amount(income: float, existing_emis: float, rate: float, tenure: int) -> int:
    """what_if: the largest amount (rounded down to Rs 1,000) that keeps DTI at or under MAX_DTI."""
    room = MAX_DTI * income - existing_emis
    if room <= 0:
        return 0
    r = rate / 12 / 100
    amount = room * ((1 + r) ** tenure - 1) / (r * (1 + r) ** tenure)
    return int(amount // 1000 * 1000)


def min_tenure(income: float, existing_emis: float, amount: float, rate: float) -> int | None:
    """what_if: the shortest tenure in the allowed range that keeps DTI at or under MAX_DTI."""
    for n in range(TERMS["tenure"][0], TERMS["tenure"][1] + 1):
        if (existing_emis + emi(amount, rate, n)) / income <= MAX_DTI:
            return n
    return None
