"""The LoanDesk application pipeline: a LangGraph WORKFLOW (fixed steps), not a free agent.

    terms -> credit -> (P1 fail / bureau down? -> decide) -> documents -> verify -> decide -> memo -> approval -> audit

- The LLM is used in exactly two places: reading the documents and writing the memo. Both are checked in code.
- The verdict comes from check_eligibility on the MCP server (policy.py), never from the model.
- Data minimisation: a failed CIBIL or a bureau error goes straight to the decision; the documents are not
  even read.
- Eligible and Rs 3 lakh or more pauses with interrupt() for a credit manager.

    run = Pipeline(llm_json, llm_text)
    out = run.start("LD-03", "docs/LD-03_salary_slip.pdf", "docs/LD-03_bank_statement.pdf", 500000, 12.5, 48)
    if out["waiting_for_approval"]: out = run.decide(out["thread_id"], approved=True, manager="CM-04")
"""

import re
import uuid
from dataclasses import asdict
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import policy
from audit import audit
from extract import ExtractionError, extract_bank_statement, extract_salary_slip
from ledger_client import Ledger
from memo import write_memo
from verify import verify_income


class AppState(TypedDict, total=False):
    applicant_id: str
    slip_path: str
    statement_path: str
    terms: dict                 # amount, rate, tenure as the officer typed them
    cibil: dict                 # get_cibil result
    documents: dict             # extracted slip + statement, or an error
    income_check: dict          # verify_income result
    decision: dict              # verdict, rule, reason, needs_approval
    facts: dict                 # the facts check_eligibility used
    memo: dict                  # text, fallback, problems
    approval: dict              # approved, manager, reason


def build(llm_json, llm_text, ledger: Ledger | None = None, checkpointer=None):
    ledger = ledger or Ledger()

    def terms_node(s: AppState) -> dict:
        t = s["terms"]
        if (p := policy.terms_problem(policy.Terms(t["amount"], t["rate"], t["tenure"]))):     # P5
            return {"decision": {"verdict": policy.CANT_DECIDE, "rule": "P5",
                                 "reason": f"Loan terms out of range: {p}.", "needs_approval": False}, "facts": {}}
        return {}

    def credit_node(s: AppState) -> dict:
        return {"cibil": ledger.call("get_cibil", applicant_id=s["applicant_id"])}

    def documents_node(s: AppState) -> dict:
        try:
            slip = extract_salary_slip(s["slip_path"], llm_json)
            st = extract_bank_statement(s["statement_path"], llm_json)
            return {"documents": {"slip": slip.model_dump(mode="json"), "statement": st.model_dump(mode="json")}}
        except ExtractionError as e:
            return {"documents": {"error": str(e)}}

    def verify_node(s: AppState) -> dict:
        from schemas import BankStatement, SalarySlip
        d = s["documents"]
        ic = verify_income(SalarySlip(**d["slip"]), BankStatement(**d["statement"]))
        ledger.call("record_verified_income", applicant_id=s["applicant_id"], monthly_income=ic.verified_income or 0,
                    income_verified=ic.income_verified, income_stable=ic.income_stable,
                    stability_reason=ic.stability_reason,
                    evidence=f"slip net {d['slip']['net_salary']}; matched months {ic.matched_months}")
        return {"income_check": asdict(ic)}

    def decide_node(s: AppState) -> dict:
        if s.get("decision"):                                  # P5 already decided in terms_node
            return {}
        if s.get("documents", {}).get("error"):
            return {"decision": {"verdict": policy.CANT_DECIDE, "rule": "DOCS", "needs_approval": False,
                                 "reason": f"Couldn't read the documents reliably: {s['documents']['error']}"},
                    "facts": {}}
        t = s["terms"]
        out = ledger.call("check_eligibility", applicant_id=s["applicant_id"], loan_amount=t["amount"],
                          annual_rate_pct=t["rate"], tenure_months=t["tenure"])
        return {"decision": {k: out[k] for k in ("verdict", "rule", "reason", "needs_approval")}, "facts": out["facts"]}

    def memo_node(s: AppState) -> dict:
        m = write_memo({"applicant_id": s["applicant_id"], "terms": s["terms"], "decision": s["decision"],
                        "facts": s.get("facts", {})}, llm_text)
        return {"memo": {"text": m.text, "fallback": m.fallback, "problems": m.problems, "drafts": m.drafts}}

    def approval_node(s: AppState) -> dict:
        request = {"applicant_id": s["applicant_id"], "loan_amount": s["terms"]["amount"],
                   "verdict": s["decision"]["verdict"], "memo": s["memo"]["text"],
                   "ask": "Approve? Reply with approved (true/false), manager ID, and a reason for a rejection."}
        while True:                                            # invalid reply -> ask again (Day 25 lesson)
            reply = interrupt(request)
            if not re.fullmatch(r"CM-\d{2,4}", str(reply.get("manager", ""))):
                request = {**request, "error": "A credit-manager ID like CM-04 is required."}
            elif not reply.get("approved") and not reply.get("reason"):
                request = {**request, "error": "A rejection needs a reason."}
            else:
                return {"approval": {"approved": bool(reply["approved"]), "manager": reply["manager"],
                                     "reason": reply.get("reason", "")}}

    def audit_node(s: AppState) -> dict:                       # after the interrupt: written exactly once
        audit("application", applicant_id=s["applicant_id"], terms=s["terms"], decision=s["decision"],
              facts=s.get("facts", {}), income_check=s.get("income_check"), memo_fallback=s["memo"]["fallback"],
              approval=s.get("approval"), tools_called=list(ledger.calls))
        return {}

    def after_terms(s: AppState) -> str:
        return "memo" if s.get("decision") else "credit"

    def after_credit(s: AppState) -> str:
        c = s["cibil"]
        if "error" in c or c["cibil_score"] < policy.MIN_CIBIL:   # P1 fail or bureau down: don't read documents
            return "decide"
        return "documents"

    def after_documents(s: AppState) -> str:
        return "decide" if s["documents"].get("error") else "verify"

    def after_memo(s: AppState) -> str:
        return "approval" if s["decision"].get("needs_approval") else "audit"

    g = StateGraph(AppState)
    for name, fn in [("terms", terms_node), ("credit", credit_node), ("documents", documents_node),
                     ("verify", verify_node), ("decide", decide_node), ("memo", memo_node),
                     ("approval", approval_node), ("audit", audit_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "terms")
    g.add_conditional_edges("terms", after_terms, ["memo", "credit"])
    g.add_conditional_edges("credit", after_credit, ["decide", "documents"])
    g.add_conditional_edges("documents", after_documents, ["decide", "verify"])
    g.add_edge("verify", "decide")
    g.add_edge("decide", "memo")
    g.add_conditional_edges("memo", after_memo, ["approval", "audit"])
    g.add_edge("approval", "audit")
    g.add_edge("audit", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver()), ledger


class Pipeline:
    def __init__(self, llm_json, llm_text, ledger: Ledger | None = None, checkpointer=None):
        self.graph, self.ledger = build(llm_json, llm_text, ledger, checkpointer)

    def _result(self, thread_id: str, state: dict) -> dict:
        waiting = state.get("__interrupt__")
        return {"thread_id": thread_id, "applicant_id": state.get("applicant_id"), "decision": state.get("decision"), "facts": state.get("facts"),
                "memo": state.get("memo"), "approval": state.get("approval"), "documents": state.get("documents"),
                "income_check": state.get("income_check"),
                "waiting_for_approval": waiting[0].value if waiting else None}

    def start(self, applicant_id, slip_path, statement_path, amount, rate, tenure) -> dict:
        thread_id = f"app-{applicant_id}-{uuid.uuid4().hex[:6]}"
        state = self.graph.invoke({"applicant_id": applicant_id, "slip_path": str(slip_path),
                                   "statement_path": str(statement_path),
                                   "terms": {"amount": amount, "rate": rate, "tenure": tenure}},
                                  {"configurable": {"thread_id": thread_id}})
        return self._result(thread_id, state)

    def decide(self, thread_id: str, approved: bool, manager: str, reason: str = "") -> dict:
        state = self.graph.invoke(Command(resume={"approved": approved, "manager": manager, "reason": reason}),
                                  {"configurable": {"thread_id": thread_id}})
        return self._result(thread_id, state)


def override(result: dict, officer: str, new_verdict: str, reason: str) -> dict:
    """An officer's deviation from the code's verdict: allowed, but only with a written reason, and always audited."""
    if new_verdict not in (policy.ELIGIBLE, policy.NOT_ELIGIBLE, policy.REFER, policy.CANT_DECIDE):
        raise ValueError(f"Unknown verdict: {new_verdict}")
    if not officer or len(reason.strip()) < 10:
        raise ValueError("An override needs the officer's ID and a reason of at least 10 characters.")
    return audit("override", applicant_id=result.get("applicant_id"), thread_id=result.get("thread_id"),
                 code_verdict=result["decision"]["verdict"], new_verdict=new_verdict, officer=officer, reason=reason)
