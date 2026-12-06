"""Income verification in code: P2 (income verified) and P7 (stable source of income).

The salary slip is one document; the bank statement is a second, independent one. Income counts as
verified only when they agree. The model never decides this.
"""

from dataclasses import dataclass
from datetime import date

from policy import MIN_TENURE_MONTHS, SLIP_MATCH_MIN_MONTHS, SLIP_MATCH_TOLERANCE, STABILITY_TOLERANCE
from schemas import BankStatement, SalarySlip


@dataclass
class IncomeCheck:
    income_verified: bool
    verified_income: float | None      # the slip's net salary, once verified
    matched_months: list[str]
    income_stable: bool | None         # None when P2 already failed (P7 not checked)
    stability_reason: str | None


def _norm(name: str) -> str:
    return " ".join(name.lower().replace(".", "").replace(",", "").split())


def months_between(start: date, pay_month: str) -> int:
    """Whole months from the date of joining to the end of the pay month."""
    y, m = map(int, pay_month.split("-"))
    return (y - start.year) * 12 + (m - start.month) + 1


def verify_income(slip: SalarySlip, statement: BankStatement) -> IncomeCheck:
    credits = sorted(statement.salary_credits, key=lambda c: c.month)[-3:]

    # P2: the slip's net salary matches the bank's salary credit within 5%, in at least 2 of 3 months
    matched = [c.month for c in credits if abs(c.amount - slip.net_salary) <= SLIP_MATCH_TOLERANCE * slip.net_salary]
    if len(matched) < SLIP_MATCH_MIN_MONTHS:
        return IncomeCheck(False, None, matched, None, None)

    # P7: same employer every month, each credit within 15% of the average, 6+ months with the employer
    problems = []
    if len({_norm(c.employer) for c in credits} | {_norm(slip.employer)}) > 1:
        problems.append("salary came from more than one employer in the last 3 months")
    avg = sum(c.amount for c in credits) / len(credits)
    irregular = [f"{c.month} (Rs {c.amount:,.0f})" for c in credits if abs(c.amount - avg) > STABILITY_TOLERANCE * avg]
    if irregular:
        problems.append(f"irregular salary credits in {', '.join(irregular)} vs an average of Rs {avg:,.0f}")
    tenure = months_between(slip.date_of_joining, slip.pay_month)
    if tenure < MIN_TENURE_MONTHS:
        problems.append(f"only {tenure} months with the current employer (minimum {MIN_TENURE_MONTHS})")

    return IncomeCheck(True, slip.net_salary, matched, not problems, "; ".join(problems) or None)
