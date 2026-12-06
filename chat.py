"""The officer chat agent: follow-up questions and what-ifs about applications, over the MCP server.

    agent = ChatAgent(chat_model)                     # a LangChain chat model with .bind_tools / .invoke
    agent.ask("Is LD-09 eligible for 5 lakh over 36 months at 14%?")
    agent.ask("What's the most they could borrow over 36 months?")      # a follow-up: same thread

What the code enforces (the model can't skip any of it):
  - Tools come only from the MCP server, through an ALLOWLIST: no write tool (record_verified_income).
  - Loan terms in a tool call must appear in the officer's own messages in this thread (no made-up rates).
  - Mohit's FACT CACHE: get_cibil / get_income results are kept per applicant for 15 minutes; a repeat lookup
    is answered from the cache without calling the server. Keyed by applicant ID, so facts never cross over.
  - The verdict in an answer must match check_eligibility's verdict from THIS turn, or code replaces it.
  - A step limit, and every turn is audited (with cache hits and their fetch times).
"""

import json
import re
import time
import uuid
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

import ledger_server
import policy
from audit import audit
from ledger_client import Ledger

CACHE_TTL_SECONDS = 15 * 60
CACHEABLE = {"get_cibil", "get_income"}
TERM_ARGS = {"loan_amount": "loan_amount", "annual_rate_pct": "annual_rate_pct", "tenure_months": "tenure_months"}
VERDICTS = [policy.NOT_ELIGIBLE, policy.ELIGIBLE, policy.REFER, policy.CANT_DECIDE]   # "Not eligible" before "Eligible"

SYSTEM = """You are LoanDesk, an assistant for credit officers at an Indian NBFC. Applicant IDs look like LD-01.

Rules:
- For any eligibility question call check_eligibility. Never decide or compute a verdict, EMI or DTI yourself.
- For "how much could they borrow" or "what tenure would work", call what_if and start the answer with "What-if:"
  (a what-if is not a verdict).
- Use only loan terms (amount, rate, tenure) the officer has stated in this conversation. If one is missing, ask.
- Facts checked earlier in this conversation may be reused: you don't need to call get_cibil again for the same applicant.
- Start the answer with the verdict exactly as check_eligibility returned it, then explain in plain words.
- If the question is not about eligibility (a recap or comparison), call no tools and start with "Summary:"."""

UNITS = {"lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "l": 1e5, "crore": 1e7, "crores": 1e7, "cr": 1e7, "k": 1e3}


def user_terms(text: str) -> dict[str, set[float]]:
    """Loan terms the officer wrote: '5 lakh', '2,00,000', '1.5L', '36 months', '3 years', '14%'."""
    q = text.lower().replace(",", "")
    amounts = {float(n) * UNITS[u] for n, u in re.findall(r"(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|cr|l|k)\b", q)}
    amounts |= {float(n) for n in re.findall(r"(?<![\d.])(\d{4,})(?![\d.%])", q)}
    months = {float(n) for n in re.findall(r"(\d+)\s*(?:months?|mo)\b", q)}
    months |= {float(n) * 12 for n in re.findall(r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\b", q)}
    rates = {float(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", q)}
    return {"loan_amount": amounts, "tenure_months": months, "annual_rate_pct": rates}


def made_up_terms(args: dict, said: str) -> list[str]:
    terms = user_terms(said)
    return [f"{k}={args[k]:g}" for k in TERM_ARGS if args.get(k) is not None
            and not any(abs(float(args[k]) - v) < 0.01 for v in terms[k])]


def grounded_numbers(trace: list[dict], said: str) -> set[str]:
    """Numbers the answer may use: anything in this conversation's tool results (ratios also as percents) or the officer's words."""
    from memo import numbers, rupees
    allowed = numbers(said) | {"1", "2", "3", "4", "5", "6"}
    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            allowed.update(numbers(f"{v}") | numbers(rupees(v)))
            if 0 < v < 1:
                allowed.update(numbers(f"{v * 100:.1f}") | numbers(f"{v * 100:.0f}") | numbers(f"{v * 100:.2f}"))
        elif isinstance(v, str):
            allowed.update(numbers(v))
    walk([t["result"] for t in trace])
    for limit in (policy.MIN_CIBIL, policy.MAX_DTI * 100, policy.APPROVAL_LIMIT, policy.MAX_LATE_EMIS):
        allowed.update(numbers(f"{limit:g}") | numbers(rupees(limit)))
    return allowed


def verdict_in(text: str) -> str | None:
    head = text.strip().lower()[:80]
    return next((v for v in VERDICTS if v.lower() in head), None)


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    turn_trace: list[dict]          # this turn's tool calls (reset each turn)


class ChatAgent:
    def __init__(self, chat_model, ledger: Ledger | None = None, max_steps: int = 6, now=time.time, context: str = ""):
        self.context = context      # the application on screen, entered by the officer: "LD-01: Rs 2,00,000 over 24 months at 13.5%"
        self.ledger = ledger or Ledger(allowed=ledger_server.CHAT_TOOLS)
        self.cache: dict[tuple[str, str], dict] = {}            # (applicant_id, tool) -> {result, fetched_at}
        self.now = now
        self.max_steps = max_steps
        self.thread_id = f"chat-{uuid.uuid4().hex[:8]}"
        self.model = chat_model.bind_tools(self._tool_schemas()) if hasattr(chat_model, "bind_tools") else chat_model
        self.graph = self._build()

    def _tool_schemas(self) -> list[dict]:
        import anyio
        from mcp.client.client import Client

        async def go():
            async with Client(self.ledger.server) as c:
                return (await c.list_tools()).tools
        return [{"type": "function", "function": {"name": t.name, "description": t.description or "",
                                                  "parameters": t.input_schema}}
                for t in anyio.run(go) if t.name in ledger_server.CHAT_TOOLS]

    def _context_note(self) -> str:
        if not self.context:
            return ""
        return (f"\n\nThe officer is looking at this application: {self.context}. \"He\", \"she\", \"they\" or \"this applicant\" "
                "means this one, and \"the same\" amount, rate or tenure means these terms.")

    def _said(self, state: ChatState) -> str:
        return "\n".join([self.context] + [m.content for m in state["messages"] if isinstance(m, HumanMessage)])

    def _run_tool(self, name: str, args: dict, said: str) -> tuple[dict, bool]:
        if name not in ledger_server.CHAT_TOOLS:
            return {"error": f"Tool {name} is not available here."}, False
        if (bad := made_up_terms(args, said)):
            return {"error": f"Refused: {', '.join(bad)} not stated by the officer. Ask for the missing loan terms."}, False
        key = (args.get("applicant_id", ""), name)
        if name in CACHEABLE and key in self.cache and self.now() - self.cache[key]["fetched_at"] < CACHE_TTL_SECONDS:
            hit = self.cache[key]
            return {**hit["result"], "cached": True, "fetched_at": time.strftime("%H:%M:%S", time.localtime(hit["fetched_at"]))}, True
        result = self.ledger.call(name, **args)
        if name in CACHEABLE and "error" not in result:
            self.cache[key] = {"result": result, "fetched_at": self.now()}
        return result, False

    def _build(self):
        def agent(state: ChatState) -> dict:
            return {"messages": [self.model.invoke([SystemMessage(SYSTEM + self._context_note())] + state["messages"])]}

        def tools(state: ChatState) -> dict:
            said, trace, msgs = self._said(state), list(state["turn_trace"]), []
            for tc in state["messages"][-1].tool_calls:
                result, cached = self._run_tool(tc["name"], tc["args"], said)
                trace.append({"tool": tc["name"], "args": tc["args"], "result": result, "cache_hit": cached})
                msgs.append(ToolMessage(json.dumps(result), tool_call_id=tc["id"], name=tc["name"]))
            return {"messages": msgs, "turn_trace": trace}

        def route(state: ChatState) -> str:
            return "tools" if state["messages"][-1].tool_calls else END

        g = StateGraph(ChatState)
        g.add_node("agent", agent)
        g.add_node("tools", tools)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route, ["tools", END])
        g.add_edge("tools", "agent")
        return g.compile(checkpointer=InMemorySaver())

    def ask(self, question: str) -> dict:
        config = {"configurable": {"thread_id": self.thread_id}, "recursion_limit": 2 * self.max_steps + 1}
        flags = []
        try:
            state = self.graph.invoke({"messages": [HumanMessage(question)], "turn_trace": []}, config)
            answer = state["messages"][-1].content
        except GraphRecursionError:
            state = self.graph.get_state(config).values
            answer, flags = "Can't decide yet: step limit reached. Please ask a narrower question.", ["step limit"]
        trace = state.get("turn_trace", [])

        # The verdict comes from code: the last check_eligibility result in THIS turn.
        checks = [t["result"] for t in trace if t["tool"] == "check_eligibility" and "verdict" in t["result"]]
        code_verdict = checks[-1]["verdict"] if checks else None
        said = verdict_in(answer)
        if code_verdict and said != code_verdict:
            answer = f"{code_verdict}. {checks[-1]['reason']}\n\n(The model's answer disagreed with the policy check and was replaced.)"
            flags.append(f"overridden: model said {said}, code said {code_verdict}")
        elif (not code_verdict and said and said != policy.CANT_DECIDE and not answer.lstrip().startswith("Summary")
              and not any(t["tool"] == "what_if" and "error" not in t["result"] for t in trace)):
            answer = f"{policy.CANT_DECIDE}: no eligibility check was run for this question. {answer}"
            flags.append("verdict without a check")

        if code_verdict == policy.CANT_DECIDE and checks[-1].get("rule") == "MISSING" and "Income" in checks[-1]["reason"]:
            aid = checks[-1].get("applicant_id", "this applicant")
            answer += (f"\n\n**Next step:** {aid}'s documents haven't been checked in this session. Select {aid} "
                       "in the sidebar and press **Run the check**, then ask again. (The chat never reads documents itself.)")

        from memo import numbers
        earlier = [{"result": json.loads(m.content)} for m in state["messages"] if isinstance(m, ToolMessage)]
        no_ids = re.sub(r"LD\W?\d+", "", answer)                     # "LD-01" (any dash) is an ID, not a number
        unchecked = sorted(numbers(no_ids) - grounded_numbers(earlier + trace, self._said(state)))
        if unchecked:                       # shown, but flagged: a number the code can't trace to a tool result
            flags.append(f"unchecked numbers: {', '.join(unchecked)}")

        audit("chat", thread_id=self.thread_id, question=question, verdict=code_verdict, flags=flags,
              tools=[{"tool": t["tool"], "cache_hit": t["cache_hit"]} for t in trace])
        return {"answer": answer, "verdict": code_verdict, "trace": trace, "flags": flags}
