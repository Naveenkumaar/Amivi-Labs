"""Adaptive fine-tuning data for constrained output, taken from the audit log. Run: python finetune_export.py

Goal of the fine-tune: a small open model that emits the fixed answer structure (answer, figures with source, caveat, status),
cites the call each figure came from, refuses when data is missing or not permitted, and explains without predicting.
It teaches the FORM of a good answer. The validator and gate still enforce; the fine-tune only lowers how often they have to.

Two kinds of rows come out of the log:
  sft         a question, the tool calls, the tool results and the answer that passed the validator (denials included, so refusals are learned)
  preference  the same question with the answer the validator accepted vs the draft it rejected (for DPO style tuning)
Numbers are replaced by placeholders (<N1>, <N2>), so the model learns to COPY figures from tool results and cannot memorise any company's
data. Fallback replies are never used as targets.
"""
import json, re
from assistant import NUM

def mask(text, table):
    def sub(m):                                  # NUM can swallow a trailing comma that belongs to the JSON
        core = m.group().rstrip(","); tail = m.group()[len(core):]
        return table.setdefault(core.replace(",", ""), f"<N{len(table) + 1}>") + tail
    return NUM.sub(sub, text)

def export(rows):
    traces = {}
    for r in rows: traces.setdefault(r.get("trace"), []).append(r)
    sft, pref = [], []
    for tid, rs in traces.items():
        q = next((r for r in rs if r["event"] == "question"), None)
        ans = next((r for r in rs if r["event"] == "answer"), None)
        checks = [r for r in rs if r["event"] == "validation"]
        if not (q and ans and checks and checks[-1]["ok"]) or ans.get("fallback"): continue      # only validated answers become targets
        t = {}
        msgs = [{"role": "user", "content": mask(q["text"], t)}]
        for c in (r for r in rs if r["event"] == "tool_call"):
            res = {k: v for k, v in c["result"].items() if k != "why"}                           # the denial reason is not shown to the model
            msgs += [{"role": "assistant", "tool_call": mask(json.dumps(c["call"]), t)}, {"role": "tool", "content": mask(json.dumps(res), t)}]
        good = mask(json.dumps(ans["text"]), t)
        sft.append({"messages": msgs + [{"role": "assistant", "content": good}]})
        pref += [{"prompt": msgs, "chosen": good, "rejected": mask(json.dumps(c["draft"]), t)} for c in checks if not c["ok"] and c.get("draft")]
    return sft, pref

if __name__ == "__main__":
    from assistant import Audit, ask
    from offline_planner import Planner
    a = Audit()
    for tok, q in [("tok-cfo-t1", "Why did gross margin drop in March?"), ("tok-analyst-t1", "Show payroll for March"), ("tok-cfo-t1", "Will customer C100 pay late?")]:
        ask(q, tok, Planner(), a)
    sft, pref = export(a.rows)
    print(f"{len(sft)} training rows, {len(pref)} preference pairs; first row:\n{json.dumps(sft[0], indent=1)[:700]}")
