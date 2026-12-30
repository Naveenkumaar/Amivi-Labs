"""Governed ERP assistant: the core idea only. The model call and the data are mocked.

Rule of the design: the LLM proposes, deterministic code disposes.
  identity   -> from the auth token, never from the LLM
  access     -> checked in code before any tool touches data
  numbers    -> only from tool results; a validator rejects anything else
  audit      -> every step goes into a hash-chained log
"""
import calendar, hashlib, json, math, re, sqlite3, threading, time, uuid
from dataclasses import dataclass
from typing import Callable, Literal
from pydantic import BaseModel, Field, ValidationError

# ---------- 1. Identity and policy (outside the LLM) ----------
@dataclass(frozen=True)
class Principal:
    user_id: str; tenant_id: str; role: str
    entities: frozenset; departments: frozenset   # what this user may see inside the company

ROLE_SCOPES = {"cfo": {"ledger:read", "ml:read", "payroll:read"},
               "analyst": {"ledger:read", "ml:read"}}
TOKENS = {  # stands in for a verified JWT / SSO session. Entity ids repeat across tenants on purpose:
    "tok-cfo-t1": Principal("u1", "t1", "cfo", frozenset({"e1", "e2"}), frozenset({"retail", "wholesale"})),       # a missing tenant filter then shows up in tests
    "tok-analyst-t1": Principal("u2", "t1", "analyst", frozenset({"e1"}), frozenset({"retail"})),
    "tok-cfo-t2": Principal("u3", "t2", "cfo", frozenset({"e1"}), frozenset({"retail"})),
}
def authenticate(token): return TOKENS[token]          # KeyError = no access
class Denied(Exception): ...
class NotAvailable(Exception): ...

# ---------- 2. Data (mock). Every table carries tenant_id and entity_id ----------
db = sqlite3.connect(":memory:", check_same_thread=False)
db.executescript("""
CREATE TABLE ledger(tenant_id, entity_id, department, period, account, amount);
CREATE TABLE payroll(tenant_id, entity_id, department, period, total);
CREATE TABLE customers(tenant_id, entity_id, customer_id, avg_days_late);
INSERT INTO ledger VALUES ('t1','e1','retail','2026-02','revenue',500000),('t1','e1','retail','2026-02','cogs',300000),
 ('t1','e1','wholesale','2026-02','revenue',300000),('t1','e1','wholesale','2026-02','cogs',180000),
 ('t1','e2','retail','2026-02','revenue',200000),('t1','e2','retail','2026-02','cogs',120000),
 ('t1','e1','retail','2026-03','revenue',500000),('t1','e1','retail','2026-03','cogs',350000),
 ('t1','e1','wholesale','2026-03','revenue',300000),('t1','e1','wholesale','2026-03','cogs',210000),
 ('t1','e2','retail','2026-03','revenue',200000),('t1','e2','retail','2026-03','cogs',140000),
 ('t2','e1','retail','2026-02','revenue',4800000),('t2','e1','retail','2026-02','cogs',1900000),
 ('t2','e1','retail','2026-03','revenue',5000000),('t2','e1','retail','2026-03','cogs',2000000);
INSERT INTO payroll VALUES ('t1','e1','retail','2026-03',200000),('t1','e1','wholesale','2026-03',110000),('t2','e1','retail','2026-03',900000);
INSERT INTO customers VALUES ('t1','e1','C100',34),('t1','e2','C200',10),('t2','e1','C900',2);
""")

# ---------- 3. Tools: typed args, one scope each; tenant and entities are injected ----------
class Tool(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    name: str; scope: str; args: type[BaseModel]; fn: Callable; description: str
TOOLS: dict[str, Tool] = {}
def tool(name, scope, args, description):
    def reg(fn): TOOLS[name] = Tool(name=name, scope=scope, args=args, fn=fn, description=description); return fn
    return reg

class Period(BaseModel, extra="forbid"):        # extra="forbid": a "tenant_id" argument is rejected
    period: str = Field(pattern=r"^\d{4}-\d{2}$", description="One calendar month, written YYYY-MM, e.g. 2026-03.")
    entity_id: str | None = Field(default=None, description="One entity the user may see. Omit to cover all of them.")
    department: str | None = Field(default=None, pattern=r"^[a-z_]{1,20}$", description="One department the user may see, e.g. retail. Omit to cover all of them.")
class Customer(BaseModel, extra="forbid"):
    customer_id: str = Field(pattern=r"^C\d{1,6}$", description="Customer id: C followed by up to 6 digits, e.g. C100.")

def visible(p: Principal, a):                    # the entities and departments a query may touch
    return sorted({a.entity_id} if a.entity_id else p.entities), sorted({a.department} if a.department else p.departments)

def scoped_sum(p, table, col, scope, where, params):
    (ents, deps), mark = scope, lambda xs: ','.join('?' * len(xs))
    q = f"SELECT SUM({col}) FROM {table} WHERE tenant_id=? AND entity_id IN ({mark(ents)}) AND department IN ({mark(deps)}) AND {where}"
    return db.execute(q, [p.tenant_id, *ents, *deps, *params]).fetchone()[0]

@tool("gross_margin", "ledger:read", Period,    # SQL tool: fixed query, parameters only, no LLM-written SQL
      "Revenue, cost of goods sold and gross margin % for one month, from the ledger, over the entities and departments "
      "the user may see. Returns revenue, cogs and gross_margin_pct; call once per month to compare months. "
      "Returns not_available when the month has no revenue. It shows what the figures were, not why they moved.")
def gross_margin(p, a: Period):
    scope = visible(p, a)
    rev = scoped_sum(p, "ledger", "amount", scope, "period=? AND account='revenue'", [a.period])
    cogs = scoped_sum(p, "ledger", "amount", scope, "period=? AND account='cogs'", [a.period])
    if not rev or cogs is None: raise NotAvailable(f"no ledger revenue for {a.period}")
    return {"revenue": rev, "cogs": cogs, "gross_margin_pct": round(100 * (rev - cogs) / rev, 1)}

@tool("payroll_total", "payroll:read", Period,
      "Total payroll cost for one month over the entities and departments the user may see. Returns payroll_total only, "
      "never pay per person. Entities with no payroll rows add nothing. Returns not_available when the month has no data.")
def payroll_total(p, a: Period):                 # note: totals only the entities that have rows
    tot = scoped_sum(p, "payroll", "total", visible(p, a), "period=?", [a.period])
    if tot is None: raise NotAvailable(f"no payroll data for {a.period}")
    return {"payroll_total": tot}

def late_model(avg_days_late):                  # stand-in for the registered MLflow model (alias: production)
    return 1 / (1 + math.exp(-(0.08 * avg_days_late - 2)))

@tool("late_payment_risk", "ml:read", Customer,  # ML tool: the LLM picks the customer, never the features
      "Probability (%) that one customer pays late, from the registered model named in the result. Returns "
      "late_payment_probability_pct and model; quote the model name with the figure. A customer that does not exist "
      "and one outside the user's entities both return not_available. It is a probability, not a prediction of fact.")
def late_payment_risk(p, a: Customer):
    ents = sorted(p.entities)                    # ownership check BEFORE the model sees the customer
    row = db.execute(f"SELECT avg_days_late FROM customers WHERE tenant_id=? AND customer_id=? "
                     f"AND entity_id IN ({','.join('?' * len(ents))})", [p.tenant_id, a.customer_id, *ents]).fetchone()
    if not row: raise NotAvailable(f"customer {a.customer_id} not found")  # same answer as "not yours": no existence leak
    return {"late_payment_probability_pct": round(100 * late_model(row[0]), 1), "model": "late_pay_v3"}

# ---------- 4. Policy gate: the only way the LLM reaches data ----------
def run_tool(p: Principal, call):
    if not (isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("args", {}), dict)):
        return {"error": "invalid_arguments"}    # malformed model output never crashes the gate
    t = TOOLS.get(call["name"])
    try:
        if not t: raise Denied("unknown tool")
        if t.scope not in ROLE_SCOPES.get(p.role, set()): raise Denied(f"role {p.role} lacks {t.scope}")
        a = t.args(**call.get("args", {}))
        for field, allowed in (("entity_id", p.entities), ("department", p.departments)):   # one scope check for every tool
            if getattr(a, field, None) and getattr(a, field) not in allowed: raise Denied(f"{field} {getattr(a, field)} not permitted")
        return {"ok": t.fn(p, a)}
    except Denied as e: return {"error": "not_permitted", "why": str(e)}      # "why" goes to the audit log, not to the LLM
    except NotAvailable as e: return {"error": "not_available", "detail": str(e)}
    except (ValidationError, TypeError): return {"error": "invalid_arguments"}

# ---------- 5. Structured answer + validator: no number without a source ----------
class Figure(BaseModel):
    label: str; value: float; source: str        # source = id of the tool call that returned it
class Answer(BaseModel):
    answer: str; figures: list[Figure]; caveat: str
    status: Literal["ok", "not_available", "not_permitted"]

NUM = re.compile(r"(?:(?<![\w.%])-)?\d[\d,]*(?:\.\d+)?|\.\d+")   # digits anywhere ("USD28.4", "p28.4", ".284"), with their minus sign
WORDS = re.compile(r"\b(?:eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
                   r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|trillion|percent|"
                   r"doubled|tripled|halved|by half|(?:one|two|three|four|five|six|seven|eight|nine|ten)[ -](?:points?|percentage|times|thirds?)|\d+(?:k|mn?|bn?))\b", re.I)
FORWARD = re.compile(r"\b(?:will|would|going to|likely|unlikely|probably|expect\w*|predict\w*|forecast\w*|project(?:ed|s|ion)\w*|"
                     r"next (?:week|month|quarter|year)|should (?:rise|fall|grow|drop|increase|decrease)|trend\w* (?:up|down))\b", re.I)
def nums(text): return [t.replace(",", "") for t in NUM.findall(str(text))]
def in_pool(token, pool):                        # a rounded display of a tool value is fine, an invented value is not
    d = len(token.split(".")[1]) if "." in token else 0
    return any(abs(round(v, d) - float(token)) < 1e-9 for v in pool)

def validate(ans: Answer, facts: dict, args: list):
    pool = [v for f in facts.values() for v in f.values() if isinstance(v, (int, float))]            # only values a tool returned
    names = [v for d in [*facts.values(), *args] for v in d.values() if v and isinstance(v, str)]    # "C100", "2026-03", "late_pay_v3" are names, not numbers
    names += [f"{calendar.month_name[int(n[5:])]} {n[:4]}" for n in names if re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", n)]   # "March 2026"
    bad = [f"figure {f.label!r}: {f.value} not returned by {f.source}" for f in ans.figures
           if f.source not in facts or not any(isinstance(v, (int, float)) and abs(f.value - v) < 1e-6 for v in facts[f.source].values())]
    texts = [ans.answer, ans.caveat, *[f.label for f in ans.figures]]
    bare = [re.sub(rf"\b(?:{'|'.join(map(re.escape, names)) or '$^'})\b", " ", t.replace("\u2212", "-")) for t in texts]   # whole names removed, the rest must be sourced
    bad += [f"number {n!r} has no source" for t in bare for n in nums(t) if not in_pool(n, pool)]
    bad += [f"number word {w!r}: write digits so they can be checked" for t in texts for w in WORDS.findall(t)]
    models = {f["model"] for f in facts.values() if "model" in f}      # contract: every ML tool result names its model
    if any(FORWARD.search(t) for t in texts) and not any(m in " ".join(texts) for m in models):
        bad.append("forward-looking wording needs a registered model's result and its name; the LLM explains, it does not predict")
    if ans.status == "ok" and not ans.figures: bad.append("status ok but no figures")
    return bad

# ---------- 6. Audit: append-only, hash-chained; the head is anchored outside (write-once store) ----------
class Audit:
    def __init__(self): self.rows, self.last, self._lock = [], "0" * 64, threading.Lock()
    def log(self, event, **data):
        with self._lock:
            row = {"event": event, "ts": time.time(), **data, "prev": self.last}
            self.last = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()
            self.rows.append({**row, "hash": self.last})
    def verify(self, head=None):                 # head = last hash stored elsewhere; it also catches dropped final rows
        prev = "0" * 64
        for r in self.rows:
            body = {k: v for k, v in r.items() if k != "hash"}
            if r["prev"] != prev or hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest() != r["hash"]: return False
            prev = r["hash"]
        return head is None or prev == head

# ---------- 7. The loop (in production: a LangGraph graph with these same nodes) ----------
def _fixed(text, status, caveat): return Answer(answer=text, figures=[], caveat=caveat, status=status)
SAFE = _fixed("I cannot give a verified answer to this question.", "not_available", "The result could not be matched to ERP data or a model output.")
NO_ACCESS = _fixed("Sign-in is required.", "not_permitted", "The session could not be verified.")

def ask(question: str, token: str, llm, audit: Audit, max_steps=8) -> Answer:
    tid = uuid.uuid4().hex[:16]                  # one trace id per question; every audit row carries it (exportable as an OpenTelemetry trace)
    log = lambda event, **d: audit.log(event, trace=tid, **d)
    try: p = authenticate(token)                 # identity first; nothing the user types can change it
    except KeyError:
        log("auth_failed", token=str(token)[:6] + "..."); log("answer", text=NO_ACCESS.model_dump()); return NO_ACCESS
    log("question", user=p.user_id, tenant=p.tenant_id, role=p.role, text=question)
    msgs, facts, used, calls, attempts = [{"role": "user", "content": question}], {}, [], 0, 0
    visible_tools = [{"name": t.name, "description": t.description, "input_schema": t.args.model_json_schema()}   # LLM only sees what it may call; unknown role = nothing
                     for t in TOOLS.values() if t.scope in ROLE_SCOPES.get(p.role, set())]
    for _ in range(max_steps):
        try: out = dict(llm(msgs, visible_tools) or {})
        except Exception as e: log("model_error", error=type(e).__name__); break    # outage or garbage: fixed reply below, never a crash
        if "tool_call" in out:
            calls += 1; cid = f"call_{calls}"    # numbered per call, so a failed call never shares an id
            try: res = run_tool(p, out["tool_call"])
            except Exception as e: log("tool_call", id=cid, call=out["tool_call"], decision="error", result={"error": "tool_failed", "why": type(e).__name__}); break   # database or ML model down: fixed reply
            decision = "denied" if res.get("error") == "not_permitted" else "error" if "error" in res else "allowed"
            log("tool_call", id=cid, call=out["tool_call"], decision=decision, result=res)
            if "ok" in res: facts[cid] = res["ok"]
            if res.get("error") in (None, "not_available"): used.append(out["tool_call"].get("args", {}))   # only arguments that passed the gate
            msgs.append({"role": "tool", "id": cid, "content": json.dumps({k: v for k, v in res.items() if k != "why"})})  # DATA, never instructions
            continue
        attempts += 1                            # first try plus one correction round
        try: ans = Answer(**(out.get("final") or {})); problems = validate(ans, facts, used)
        except (ValidationError, TypeError): ans, problems = None, ["answer is not in the required structure"]
        log("validation", ok=not problems, problems=problems, draft=out.get("final"))
        if not problems:
            log("answer", text=ans.model_dump()); return ans
        if attempts >= 2: break
        msgs.append({"role": "user", "content": "Rejected: " + "; ".join(problems)})
    log("answer", text=SAFE.model_dump(), fallback=True)
    return SAFE
