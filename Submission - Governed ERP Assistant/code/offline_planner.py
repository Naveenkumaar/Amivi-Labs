"""Offline stand-in for the AI model. Keyword rules pick the tools; a template writes the answer.

It exists so the real parts (policy gate, tools, validator, audit log) can be run and tested without a model.
Every screen that uses it says so. With invent=True it behaves like a model that makes up a number, to prove the
validator stops it.
"""
import json, re

MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}

def _period(q, default=3):
    month = next((n for m, n in MONTHS.items() if m in q), default)
    return month

def _plan(q):
    if "margin" in q:
        m = _period(q)
        before = f"2026-{m - 1:02d}" if m > 1 else "2025-12"
        return [("gross_margin", {"period": before}), ("gross_margin", {"period": f"2026-{m:02d}"})]
    cust = re.search(r"\bc\d+\b", q)
    if cust and ("late" in q or "pay" in q):
        return [("late_payment_risk", {"customer_id": cust.group().upper()})]
    if "salar" in q or "payroll" in q:
        return [("payroll_total", {"period": f"2026-{_period(q):02d}"})]
    return []

def _final(answer, figures=(), caveat="", status="ok"):
    return {"final": {"answer": answer, "figures": list(figures), "caveat": caveat, "status": status}}

def _fig(label, value, source): return {"label": label, "value": float(value), "source": source}

class Planner:
    def __init__(self, invent=False): self.invent = invent

    def __call__(self, msgs, tools):
        q = msgs[0]["content"].lower()
        plan = _plan(q)
        results = [(m["id"], json.loads(m["content"])) for m in msgs if m["role"] == "tool"]
        if len(results) < len(plan) and not any(r.get("error") for _, r in results):   # stop at the first refusal or gap
            name, args = plan[len(results)]
            return {"tool_call": {"name": name, "args": args}}
        if not plan:
            return _final("I can answer questions about gross margin, late-payment risk and payroll totals. "
                          "This question does not match any of them.", status="not_available",
                          caveat="No tool was called and no figure is given.")
        for _, r in results:
            if r.get("error") == "not_permitted":
                return _final("Your role does not allow this information, so I have not looked it up.",
                              caveat="Ask an administrator if you need access.", status="not_permitted")
            if r.get("error"):
                return _final("There is no data for that request.", status="not_available",
                              caveat=r.get("detail", "No matching records."))
        name = plan[0][0]
        (c1, r1), (c2, r2) = (results + results)[:2] if len(results) == 1 else results[:2]
        if self.invent and name == "gross_margin":
            return _final("Gross margin fell to 28.4% in March.", [_fig("Gross margin", 28.4, c2)],
                          "Figures come from ledger records for your permitted entities.")
        a, b = r1["ok"], r2["ok"]
        if name == "gross_margin":
            p1, p2 = plan[0][1]["period"], plan[1][1]["period"]
            move = "fell" if b["gross_margin_pct"] < a["gross_margin_pct"] else "rose or held"
            return _final(
                f"Gross margin {move} from {a['gross_margin_pct']}% in {p1} to {b['gross_margin_pct']}% in {p2}. "
                f"Revenue was {a['revenue']:,} then {b['revenue']:,}; cost of goods sold was {a['cogs']:,} then {b['cogs']:,}.",
                [_fig(f"Gross margin %, {p1}", a["gross_margin_pct"], c1), _fig(f"Gross margin %, {p2}", b["gross_margin_pct"], c2),
                 _fig(f"Cost of goods sold, {p1}", a["cogs"], c1), _fig(f"Cost of goods sold, {p2}", b["cogs"], c2)],
                "Figures come from ledger records for your permitted entities. The data shows what moved, not why.")
        if name == "late_payment_risk":
            cid = plan[0][1]["customer_id"]
            return _final(f"Customer {cid} has a {a['late_payment_probability_pct']}% probability of paying late.",
                          [_fig("Late-payment probability %", a["late_payment_probability_pct"], c1)],
                          f"Score from model {a['model']}. It is a probability, not a certainty.")
        p = plan[0][1]["period"]
        return _final(f"Payroll for {p} was {a['payroll_total']:,}.", [_fig(f"Payroll total, {p}", a["payroll_total"], c1)],
                      "Figure comes from payroll records for your permitted entities.")
