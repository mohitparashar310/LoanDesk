"""What extraction may produce: typed fields only.

There is deliberately no free-text field (no "notes", no "remarks"). Text inside a document that tries to
instruct the AI has nowhere to go: only names, dates and numbers leave the extraction step.
"""

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SalarySlip(BaseModel):
    model_config = ConfigDict(extra="forbid")           # an extra field (e.g. "notes") is rejected, not dropped

    employee_name: str = Field(min_length=2, max_length=80)
    employer: str = Field(min_length=2, max_length=80)
    date_of_joining: date
    pay_month: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$", description="YYYY-MM")
    gross_salary: float = Field(gt=0, lt=10_000_000)
    net_salary: float = Field(gt=0, lt=10_000_000)

    @field_validator("net_salary")
    @classmethod
    def net_not_above_gross(cls, v, info):
        gross = info.data.get("gross_salary")
        if gross is not None and v > gross:
            raise ValueError("net salary can't be more than gross salary")
        return v


class SalaryCredit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    month: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$", description="YYYY-MM of the credit")
    amount: float = Field(gt=0, lt=10_000_000)
    employer: str = Field(min_length=2, max_length=80, description="the employer named in the narration")


class BankStatement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account_holder: str = Field(min_length=2, max_length=80)
    salary_credits: list[SalaryCredit] = Field(min_length=1, max_length=12,
                                               description="ONLY salary credits, one per month; no other transactions")
