"""LoanDesk: Streamlit app (application-first).

    uv run streamlit run app.py

1. Pick a synthetic applicant (their salary slip and bank statement load automatically), check the terms.
2. Run the check: documents read, income verified, policy applied in code, memo drafted and checked.
3. Eligible and Rs 3 lakh or more: a credit manager approves or rejects. Any verdict: an officer may override
   with a written reason. Both are audited.
4. Ask follow-up questions in the chat ("what's the most they could borrow over 48 months?").

All data is synthetic. On Streamlit Cloud, put GROQ_API_KEY in the app's secrets.
"""

import json
import os
from pathlib import Path

import streamlit as st

import audit as audit_mod
import llm
import policy
from data.applicants import APPLICANTS, BY_ID
from pipeline import Pipeline, override

DOCS = Path(__file__).parent / "docs"
COLOURS = {policy.ELIGIBLE: "green", policy.NOT_ELIGIBLE: "red", policy.REFER: "orange", policy.CANT_DECIDE: "gray"}

LABELS = {"cibil": "CIBIL score", "income_verified": "Income verified", "verified_income": "Verified monthly income",
          "income_stable": "Income stable", "stability_reason": "Stability note", "existing_emis": "Existing EMIs",
          "new_emi": "New EMI", "dti": "Debt-to-income", "late_emis": "Late EMIs (6 months)", "bureau_error": "Bureau error"}


def show(key: str, v) -> str:
    from memo import rupees
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if key == "dti":
        return f"{v:.1%}"
    if key in ("verified_income", "existing_emis", "new_emi"):
        return rupees(v) + " / month"
    return str(v)


st.set_page_config(page_title="LoanDesk", page_icon="🏦", layout="wide")
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ.setdefault("GROQ_API_KEY", st.secrets["GROQ_API_KEY"])
except Exception:
    pass                                                     # no secrets file locally: .env is used instead
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@st.cache_resource
def models():
    return llm.Counted(llm.groq_json()), llm.Counted(llm.groq_text())


def pipeline() -> Pipeline:
    if "pipeline" not in st.session_state:                   # one per browser session: keeps paused approvals
        j, t = models()
        st.session_state.pipeline = Pipeline(j, t)
    return st.session_state.pipeline


def llm_free_terms(r) -> str:
    t = st.session_state.get("terms", {})
    from memo import rupees
    return f"{rupees(t['amount'])} over {t['tenure']} months at {t['rate']:g}% a year" if t else "terms not set"


def chat_agent():
    r = st.session_state.get("result")
    context = (f"{r['applicant_id']}: {llm_free_terms(r)}" if r else "")
    if "chat" in st.session_state:
        st.session_state.chat.context = context                  # same applicant, maybe new terms
    else:
        from langchain_groq import ChatGroq
        from chat import ChatAgent
        st.session_state.chat = ChatAgent(ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0),
                                          context=context)
        st.session_state.chat_log = []
    return st.session_state.chat


st.title("🏦 LoanDesk")
st.caption("An agentic loan desk for credit officers. The LLM reads documents and writes the memo; "
           "the verdict and every number come from code. All applicants and documents are synthetic.")

# --- 1. The application --------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Application")
    labels = {a["id"]: f"{a['id']} · {a['name']}" for a in APPLICANTS}
    aid = st.selectbox("Applicant", list(labels), format_func=labels.get)
    a = BY_ID[aid]
    st.caption(f"Scenario: expected **{a['expected']['verdict']}** ({a['expected']['rule']})"
               + (" · injected note in the salary slip" if a["injection"] else ""))
    amount = st.number_input("Loan amount (Rs)", min_value=0, value=int(a["terms"]["amount"]), step=10000)
    rate = st.number_input("Interest rate (% a year)", min_value=0.0, value=float(a["terms"]["rate"]), step=0.25)
    tenure = st.number_input("Tenure (months)", min_value=1, value=int(a["terms"]["tenure"]), step=6)
    slip, statement = DOCS / f"{aid}_salary_slip.pdf", DOCS / f"{aid}_bank_statement.pdf"
    c1, c2 = st.columns(2)
    c1.download_button("Salary slip", slip.read_bytes(), slip.name, "application/pdf")
    c2.download_button("Bank statement", statement.read_bytes(), statement.name, "application/pdf")
    run = st.button("Run the check", type="primary", width="stretch")

if run:
    with st.spinner("Reading documents, verifying income, applying the policy, drafting the memo..."):
        j, t = models()
        j0, t0 = j.calls, t.calls
        p = pipeline()
        p.ledger.calls.clear()
        st.session_state.result = p.start(aid, slip, statement, amount, rate, int(tenure))
        st.session_state.cost = {"extraction": j.calls - j0, "memo": t.calls - t0, "tools": list(p.ledger.calls)}
        if st.session_state.get("chat_for") != aid:           # a new applicant: start a fresh conversation
            st.session_state.pop("chat", None)
            st.session_state.chat_log = []
        st.session_state.chat_for = aid
        st.session_state.terms = {"amount": amount, "rate": rate, "tenure": int(tenure)}

res = st.session_state.get("result")
if not res:
    st.info("Pick an applicant in the sidebar and press **Run the check**.")
else:
    d = res["decision"]
    st.subheader(f":{COLOURS[d['verdict']]}[{d['verdict']}]  ·  {res['applicant_id']}")
    st.caption(f"Deciding rule **{d['rule']}**: {d['reason']}")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Decision memo")
        if res["memo"]["fallback"]:
            st.warning("The model's drafts failed the number check, so this memo was written by code.")
        st.markdown(res["memo"]["text"].replace("\n", "  \n"))
    with right:
        st.markdown("#### Facts used (from code)")
        f = res["facts"] or {}
        st.dataframe([{"Fact": LABELS.get(k, k.replace("_", " ")), "Value": show(k, v)} for k, v in f.items() if v is not None],
                     hide_index=True, width="stretch")
        cost = st.session_state.get("cost", {})
        st.caption(f"LLM calls: {cost.get('extraction', 0)} extraction + {cost.get('memo', 0)} memo · "
                   f"MCP tools: {', '.join(cost.get('tools', [])) or 'none'}")

    with st.expander("What was read from the documents"):
        if res.get("documents"):
            st.json(res["documents"])
        else:
            st.write("Not read: the decision didn't need them (data minimisation).")
        if res.get("income_check"):
            st.json(res["income_check"])

    # --- 2. Approval ------------------------------------------------------------------------------------------
    if res["waiting_for_approval"]:
        w = res["waiting_for_approval"]
        st.markdown("#### ⏸ Waiting for a credit manager")
        if w.get("error"):
            st.error(w["error"])
        with st.form("approval"):
            manager = st.text_input("Credit-manager ID", placeholder="CM-04")
            reason = st.text_input("Reason (required to reject)")
            ok, no = st.columns(2)
            if ok.form_submit_button("Approve", type="primary"):
                st.session_state.result = pipeline().decide(res["thread_id"], True, manager, reason)
                st.rerun()
            if no.form_submit_button("Reject"):
                st.session_state.result = pipeline().decide(res["thread_id"], False, manager, reason)
                st.rerun()
    elif res.get("approval"):
        ap = res["approval"]
        st.success(f"{'Approved' if ap['approved'] else 'Rejected'} by {ap['manager']}" +
                   (f": {ap['reason']}" if ap["reason"] else ""))

    with st.expander("Officer override (deviation from the policy)"):
        with st.form("override"):
            officer = st.text_input("Officer ID", placeholder="CO-17")
            new = st.selectbox("New verdict", [v for v in COLOURS if v != d["verdict"]])
            why = st.text_area("Reason (at least 10 characters; it goes in the audit log)")
            if st.form_submit_button("Record override"):
                try:
                    override(res, officer, new, why)
                    st.success(f"Override recorded: {d['verdict']} → {new}")
                except ValueError as e:
                    st.error(str(e))

# --- 3. Chat ---------------------------------------------------------------------------------------------------
st.divider()
head, clear = st.columns([5, 1])
head.markdown(f"#### Ask about {st.session_state.get('chat_for', 'an application')}")
if clear.button("Clear chat"):
    st.session_state.pop("chat", None)
    st.session_state.chat_log = []
st.caption("e.g. *Is LD-09 eligible for 5 lakh over 36 months at 14%?* · *What's the most they could borrow over "
           "48 months?* The chat only sees applicants whose documents were checked above.")
agent = chat_agent()
import ledger_server
checked = sorted(ledger_server.VERIFIED)
st.caption("Documents checked so far: " + (", ".join(checked) if checked else "none yet. Run the check above first."))
messages = st.container()                                    # messages above, the question box below them
for role, text in st.session_state.chat_log:
    messages.chat_message(role).markdown(text)
if q := st.container().chat_input("Your question"):
    st.session_state.chat_log.append(("user", q))
    messages.chat_message("user").markdown(q)
    with messages, st.spinner("Checking..."):
        out = agent.ask(q)
    answer = out["answer"] + (f"\n\n_⚠ {'; '.join(out['flags'])}_" if out["flags"] else "")
    st.session_state.chat_log.append(("assistant", answer))
    messages.chat_message("assistant").markdown(answer)

with st.expander("Audit log (personal data masked)"):
    log = audit_mod.AUDIT_LOG
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines()[-8:][::-1]:
            st.code(json.dumps(json.loads(line), indent=1)[:1500], language="json")
    else:
        st.write("Nothing yet.")
