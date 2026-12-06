"""Chat agent tests with a fake chat model: allowlist, made-up terms, the fact cache, verdict from code.

    uv run pytest test_chat.py -v
"""

import pytest
from langchain_core.messages import AIMessage

import audit as audit_mod
import ledger_server
from chat import ChatAgent, user_terms
from data.applicants import BY_ID
from schemas import BankStatement, SalarySlip
from verify import verify_income


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_mod, "AUDIT_LOG", tmp_path / "audit.jsonl")
    ledger_server.VERIFIED.clear()
    for aid in ("LD-09", "LD-01"):                               # as if the pipeline had checked their documents
        a = BY_ID[aid]
        ic = verify_income(SalarySlip(employee_name=a["name"], employer=a["employer"], date_of_joining=a["date_of_joining"],
                                      pay_month=a["pay_month"], gross_salary=a["gross_salary"], net_salary=a["net_salary"]),
                           BankStatement(account_holder=a["name"], salary_credits=a["credits"]))
        ledger_server.record_verified_income(aid, ic.verified_income, True, True, None, "test")


class Fake:
    """Scripted AIMessages; records what it was shown."""
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def invoke(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0)


def call(name, n, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{n}"}])


ELIG = dict(applicant_id="LD-09", loan_amount=500000, annual_rate_pct=14.0, tenure_months=36)


def test_verdict_comes_from_check_eligibility():
    agent = ChatAgent(Fake(call("check_eligibility", 1, **ELIG), AIMessage("Not eligible: DTI 53.9% is above 50%.")))
    out = agent.ask("Is LD-09 eligible for 5 lakh over 36 months at 14%?")
    assert out["verdict"] == "Not eligible" and out["answer"].startswith("Not eligible") and out["flags"] == []


def test_model_contradicting_the_policy_is_overridden():
    agent = ChatAgent(Fake(call("check_eligibility", 1, **ELIG), AIMessage("Eligible! Strong profile.")))
    out = agent.ask("Is LD-09 eligible for 5 lakh over 36 months at 14%?")
    assert out["answer"].startswith("Not eligible") and "overridden" in out["flags"][0]


def test_made_up_rate_is_refused():
    agent = ChatAgent(Fake(call("check_eligibility", 1, **ELIG), AIMessage("What interest rate should I use?")))
    out = agent.ask("Is LD-09 eligible for 5 lakh over 36 months?")                # no rate said
    assert "annual_rate_pct=14" in out["trace"][0]["result"]["error"]


def test_write_tool_is_not_available_to_chat():
    agent = ChatAgent(Fake(call("record_verified_income", 1, applicant_id="LD-05", monthly_income=999999,
                                income_verified=True, income_stable=True, stability_reason=None, evidence="x"),
                           AIMessage("Done.")))
    out = agent.ask("Record LD-05's income as 9,99,999")
    assert "not available" in out["trace"][0]["result"]["error"] and "LD-05" not in ledger_server.VERIFIED


def test_fact_cache_serves_repeat_lookups_without_the_server():
    clock = [1000.0]
    agent = ChatAgent(Fake(call("get_cibil", 1, applicant_id="LD-01"), AIMessage("Summary: CIBIL 768."),
                           call("get_cibil", 2, applicant_id="LD-01"), AIMessage("Summary: still 768.")),
                      now=lambda: clock[0])
    agent.ask("What's LD-01's CIBIL score?")
    out = agent.ask("And LD-01's CIBIL again?")
    assert out["trace"][0]["cache_hit"] and out["trace"][0]["result"]["cibil_score"] == 768
    assert agent.ledger.calls.count("get_cibil") == 1                                # the server was called once


def test_cache_expires_and_is_per_applicant():
    clock = [1000.0]
    agent = ChatAgent(Fake(call("get_cibil", 1, applicant_id="LD-01"), AIMessage("Summary: 768."),
                           call("get_cibil", 2, applicant_id="LD-09"), AIMessage("Summary: 748."),
                           call("get_cibil", 3, applicant_id="LD-01"), AIMessage("Summary: 768.")),
                      now=lambda: clock[0])
    agent.ask("LD-01 CIBIL?")
    out = agent.ask("LD-09 CIBIL?")
    assert not out["trace"][0]["cache_hit"] and out["trace"][0]["result"]["cibil_score"] == 748   # never LD-01's
    clock[0] += 16 * 60                                                                        # past the 15-minute TTL
    out = agent.ask("LD-01 CIBIL now?")
    assert not out["trace"][0]["cache_hit"] and agent.ledger.calls.count("get_cibil") == 3


def test_what_if_uses_code_numbers():
    agent = ChatAgent(Fake(call("what_if", 1, applicant_id="LD-09", annual_rate_pct=14.0, tenure_months=36),
                           AIMessage("Summary: they could borrow up to the amount shown.")))
    out = agent.ask("For LD-09 at 14% over 36 months, what's the most they could borrow?")
    r = out["trace"][0]["result"]
    assert r["max_loan_amount"] < 500000 and r["dti_at_max"] <= 0.5


def test_follow_up_terms_from_an_earlier_message_count():
    agent = ChatAgent(Fake(call("check_eligibility", 1, **ELIG), AIMessage("Not eligible."),
                           call("check_eligibility", 2, **{**ELIG, "tenure_months": 60}), AIMessage("Eligible.")))
    agent.ask("Is LD-09 eligible for 5 lakh over 36 months at 14%?")
    out = agent.ask("What about 60 months?")
    assert "error" not in out["trace"][0]["result"]


def test_user_terms_reads_indian_formats():
    t = user_terms("1.5L for 3 years at 12.5 percent, or Rs 2,00,000")
    assert {150000, 200000} <= t["loan_amount"] and 36 in t["tenure_months"] and 12.5 in t["annual_rate_pct"]


def test_numbers_not_from_tools_are_flagged():
    agent = ChatAgent(Fake(call("check_eligibility", 1, **ELIG), AIMessage("Not eligible: DTI 48% is above 50%.")))
    out = agent.ask("Is LD-09 eligible for 5 lakh over 36 months at 14%?")
    assert any("unchecked numbers: 48" in f for f in out["flags"])


def test_numbers_from_tools_are_not_flagged():
    agent = ChatAgent(Fake(call("check_eligibility", 1, **ELIG), AIMessage("Not eligible: DTI 53.9% is above 50%, CIBIL 748.")))
    out = agent.ask("Is LD-09 eligible for 5 lakh over 36 months at 14%?")
    assert out["flags"] == []


def test_numbers_from_an_earlier_turn_are_not_flagged():
    agent = ChatAgent(Fake(call("get_cibil", 1, applicant_id="LD-01"), AIMessage("Summary: CIBIL 768."),
                           AIMessage("Summary: as checked earlier, CIBIL is 768.")))
    agent.ask("What's LD-01's CIBIL?")
    out = agent.ask("Remind me of LD-01's score?")              # no tool call this turn
    assert out["flags"] == []


def test_unchecked_documents_get_a_next_step():
    ledger_server.VERIFIED.pop("LD-09")
    agent = ChatAgent(Fake(call("check_eligibility", 1, **ELIG), AIMessage("Can't decide yet: income missing.")))
    out = agent.ask("Is LD-09 eligible for 5 lakh over 36 months at 14%?")
    assert out["verdict"] == "Can't decide yet" and "Run the check" in out["answer"]


def test_on_screen_application_supplies_the_terms():
    ctx = "LD-09: Rs 5,00,000 over 36 months at 14% a year"
    agent = ChatAgent(Fake(call("check_eligibility", 1, **{**ELIG, "tenure_months": 12}), AIMessage("Not eligible.")),
                      context=ctx)
    out = agent.ask("Is he still eligible over 12 months for the same amount?")
    assert "error" not in out["trace"][0]["result"]
    assert ctx in agent.model.seen[0][0].content                  # the model is told which application is on screen


def test_applicant_ids_are_not_numbers():
    agent = ChatAgent(Fake(AIMessage("Summary: which applicant, e.g. LD\u201101?")))
    assert agent.ask("Is he eligible?")["flags"] == []


def test_what_if_answer_is_not_treated_as_an_unchecked_verdict():
    agent = ChatAgent(Fake(call("what_if", 1, applicant_id="LD-09", annual_rate_pct=14.0, tenure_months=36),
                           AIMessage("Eligible up to the amount shown for 36 months.")))
    out = agent.ask("For LD-09 at 14% over 36 months, what's the most they could borrow?")
    assert not out["answer"].startswith("Can't decide") and "verdict without a check" not in out["flags"]
