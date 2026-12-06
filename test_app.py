"""Smoke test of the Streamlit app with fake LLMs (no API calls): run a case, approve it.

    uv run pytest test_app.py -v
"""

import json

import pytest
from streamlit.testing.v1 import AppTest

import audit as audit_mod
import ledger_server
import llm
from data.applicants import APPLICANTS


def fake_json(prompt):
    a = next(x for x in APPLICANTS if x["name"] in prompt.split("DOCUMENT:")[1])
    if "a salary slip" in prompt:
        return json.dumps({"employee_name": a["name"], "employer": a["employer"], "date_of_joining": a["date_of_joining"],
                           "pay_month": a["pay_month"], "gross_salary": a["gross_salary"], "net_salary": a["net_salary"]})
    return json.dumps({"account_holder": a["name"], "salary_credits": a["credits"]})


def fake_text(prompt):
    verdict = prompt.split('Line 1 exactly: "Verdict: ')[1].split('"')[0]
    return f"Verdict: {verdict}\n- Checked.\nNext step: review."


def applicant(at):
    return next(s for s in at.selectbox if s.label == "Applicant")


class FakeChat:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        return AIMessage("Summary: nothing to check.")


@pytest.fixture(autouse=True)
def fakes(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "groq_json", lambda: fake_json)
    monkeypatch.setattr(llm, "groq_text", lambda: fake_text)
    monkeypatch.setattr(audit_mod, "AUDIT_LOG", tmp_path / "audit.jsonl")
    import langchain_groq
    monkeypatch.setattr(langchain_groq, "ChatGroq", lambda **kw: FakeChat())
    ledger_server.VERIFIED.clear()


def test_run_and_approve_ld03():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    applicant(at).select("LD-03").run()
    [b for b in at.button if b.label == "Run the check"][0].click().run()                                   # "Run the check"
    assert "Eligible" in at.subheader[0].value
    assert any("Waiting for a credit manager" in m.value for m in at.markdown)
    at.text_input[0].input("CM-04")                               # inside a form: set, then submit
    at.button(key="FormSubmitter:approval-Approve").click().run()
    assert any("Approved by CM-04" in s.value for s in at.success)


def test_low_cibil_shows_not_eligible_without_documents():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    applicant(at).select("LD-05").run()
    [b for b in at.button if b.label == "Run the check"][0].click().run()
    assert "Not eligible" in at.subheader[0].value


def test_chat_resets_when_the_applicant_changes():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    applicant(at).select("LD-09").run()
    [b for b in at.button if b.label == "Run the check"][0].click().run()
    at.chat_input[0].set_value("Is LD-09 eligible?").run()
    assert len(at.chat_message) == 2
    [b for b in at.button if b.label == "Run the check"][0].click().run()          # same applicant: chat kept
    assert len(at.chat_message) == 2
    applicant(at).select("LD-05").run()
    [b for b in at.button if b.label == "Run the check"][0].click().run()          # new applicant: fresh chat
    assert len(at.chat_message) == 0
