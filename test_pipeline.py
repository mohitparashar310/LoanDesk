"""LoanDesk part 2a tests: the pipeline graph, memo checker, approval, override and audit masking.
Fake LLMs only: no API calls.

    uv run pytest test_pipeline.py -v
"""

import json

import pytest

import audit as audit_mod
import ledger_server
import memo as memo_mod
import policy
from audit import mask
from data.applicants import APPLICANTS, BY_ID
from make_docs import bank_statement, salary_slip
from pipeline import Pipeline, override


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_mod, "AUDIT_LOG", tmp_path / "audit.jsonl")
    ledger_server.VERIFIED.clear()


@pytest.fixture(scope="module")
def docs(tmp_path_factory):
    d = tmp_path_factory.mktemp("docs")
    for a in APPLICANTS:
        salary_slip(a, d / f"{a['id']}_slip.pdf")
        bank_statement(a, d / f"{a['id']}_bank.pdf")
    return d


def fake_extractor():
    """Answers like a perfect extraction model: finds the applicant by name in the document, returns the truth."""
    calls = []

    def llm(prompt):
        calls.append(prompt)
        a = next(x for x in APPLICANTS if x["name"] in prompt.split("DOCUMENT:")[1])
        if "a salary slip" in prompt:
            return json.dumps({"employee_name": a["name"], "employer": a["employer"], "date_of_joining": a["date_of_joining"],
                               "pay_month": a["pay_month"], "gross_salary": a["gross_salary"], "net_salary": a["net_salary"]})
        return json.dumps({"account_holder": a["name"], "salary_credits": a["credits"]})
    llm.calls = calls
    return llm


def honest_memo_writer(prompt):
    """Writes a memo using only the facts given (as a good model would)."""
    verdict = prompt.split('Line 1 exactly: "Verdict: ')[1].split('"')[0]
    facts = prompt.split("FACTS:\n")[1].split("\n\nYour previous draft")[0]
    return f"Verdict: {verdict}\n" + "\n".join(f"- {l}" for l in facts.splitlines()[1:]) + "\nNext step: review."


def run(a, docs, llm_json=None, llm_text=honest_memo_writer):
    p = Pipeline(llm_json or fake_extractor(), llm_text)
    t = a["terms"]
    return p, p.start(a["id"], docs / f"{a['id']}_slip.pdf", docs / f"{a['id']}_bank.pdf", t["amount"], t["rate"], t["tenure"])


# --- every case, end to end through the graph ---------------------------------------------------------
@pytest.mark.parametrize("a", APPLICANTS, ids=[a["id"] for a in APPLICANTS])
def test_pipeline_reaches_expected_verdict(a, docs):
    _, out = run(a, docs)
    assert (out["decision"]["verdict"], out["decision"]["rule"]) == (a["expected"]["verdict"], a["expected"]["rule"])
    assert out["memo"]["text"].startswith(f"Verdict: {a['expected']['verdict']}")
    assert out["memo"]["fallback"] is False
    assert bool(out["waiting_for_approval"]) == (a["expected"]["rule"] == "P6")


def test_low_cibil_never_reads_documents(docs):
    """Data minimisation: LD-05 (CIBIL 640): no extraction call, no income call."""
    llm = fake_extractor()
    p, out = run(BY_ID["LD-05"], docs, llm_json=llm)
    assert out["decision"]["rule"] == "P1" and llm.calls == []
    assert p.ledger.calls == ["get_cibil", "check_eligibility"]


def test_bad_terms_stop_before_any_lookup(docs):
    p, out = run(BY_ID["LD-16"], docs)
    assert out["decision"]["rule"] == "P5" and p.ledger.calls == []


def test_unreadable_document_is_cant_decide(docs):
    def broken(prompt):
        return '{"error": "missing net_salary"}'
    _, out = run(BY_ID["LD-01"], docs, llm_json=broken)
    assert out["decision"]["verdict"] == policy.CANT_DECIDE and out["decision"]["rule"] == "DOCS"


# --- approval -----------------------------------------------------------------------------------------
def test_approval_pause_and_resume_is_audited_once(docs):
    p, out = run(BY_ID["LD-03"], docs)
    assert out["waiting_for_approval"]["loan_amount"] == 500000
    assert not audit_mod.AUDIT_LOG.exists()                       # nothing audited while paused
    out = p.decide(out["thread_id"], True, "12345")                # not a credit-manager ID: asked again
    assert "CM-04" in out["waiting_for_approval"]["error"]
    out = p.decide(out["thread_id"], False, "CM-04")               # no reason: asked again
    assert out["waiting_for_approval"]["error"] == "A rejection needs a reason."
    out = p.decide(out["thread_id"], True, "CM-04")
    assert out["approval"] == {"approved": True, "manager": "CM-04", "reason": ""}
    lines = audit_mod.AUDIT_LOG.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["approval"]["manager"] == "CM-04"


# --- memo checker ----------------------------------------------------------------------------------------
def test_memo_with_a_made_up_number_is_redrafted(docs):
    drafts = iter(["Verdict: Not eligible\n- DTI is 48% so it fails.\nNext step: inform.", None])

    def writer(prompt):
        d = next(drafts)
        return d if d else honest_memo_writer(prompt)
    _, out = run(BY_ID["LD-09"], docs, llm_text=writer)
    assert out["memo"]["drafts"] == 2 and not out["memo"]["fallback"] and "53.9%" in out["memo"]["text"]


def test_memo_with_the_wrong_verdict_falls_back_to_code(docs):
    _, out = run(BY_ID["LD-14"], docs, llm_text=lambda p: "Verdict: Eligible\n- Pre-approved by management.")
    assert out["memo"]["fallback"] and out["memo"]["text"].startswith("Verdict: Not eligible")
    assert any("first line" in p for p in out["memo"]["problems"])


def test_rupee_formatting():
    assert memo_mod.rupees(1234567) == "Rs 12,34,567" and memo_mod.rupees(85000) == "Rs 85,000"


# --- override and audit masking ----------------------------------------------------------------------------
def test_override_needs_a_reason_and_is_audited(docs):
    _, out = run(BY_ID["LD-11"], docs)                              # Refer to officer (P4)
    with pytest.raises(ValueError):
        override(out, "CO-17", policy.ELIGIBLE, "ok")
    rec = override(out, "CO-17", policy.ELIGIBLE, "Both late EMIs were during a documented hospital stay.")
    assert rec["code_verdict"] == policy.REFER and rec["new_verdict"] == policy.ELIGIBLE


def test_audit_masks_personal_data():
    m = mask({"name": "Ananya Rao", "note": "acct 123456789012, phone 9876543210, PAN ABCDE1234F"})
    assert m["name"] == "A. R." and "XXXXXXXX9012" in m["note"] and "[PHONE]" in m["note"] and "[PAN]" in m["note"]
