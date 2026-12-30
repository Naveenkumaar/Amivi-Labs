# A governed AI assistant for the ERP platform

Real and tested in the code: sign-in rules, tool gate, queries, answer checks, audit log. Stood in for: the AI model (a scripted planner), the data, the late-payment model, the identity service. Items marked "production" are design, not code.

## 1. Proposed solution

The model proposes, code decides. It never sees credentials, writes SQL, does arithmetic or decides who the user is.

```
question + session token
 1 Identity service    token -> user, company, role, entities, departments   (not the model)
 2 Coordinator         (production) code routes to a specialist: ledger | risk | anomaly; each sees only its tools
 3 Specialist agent    picks a tool, answers in the fixed schema (production: fine-tuned open model)
 4 MCP gateway         (production) one tool list, permissions and rate limits for every client
 5 Policy gate         tool known? permission held? arguments valid? entity and department allowed? else denied + logged
 6 Tools               fixed queries, company filter added by code; ML tools call models (production: semantic layer, model registry)
 7 Answer validator    every figure cites its tool call, every number is in a result, else one retry, then a fixed reply
 8 Audit log + trace   hash-chained, one trace id per question
```

**Access** is enforced in steps 1, 5 and 6 in code, never in the prompt, and in production again in the database (row filters and column masks on Unity Catalog, or Postgres row-level security).

**Tools and ML models.** Each tool has a name, one permission and typed arguments with no company field. The model never writes SQL. In production, business terms resolve through a semantic layer: governed metric views plus an ontology linking company, entity, customer, metric and permission. The late-payment score is a tool (a formula stands in for the model); in production the cash-flow forecast and anomaly detector are registered models wrapped the same way. The LLM picks the tool and explains the result; predicting is the models' job.

**Output.** A Pydantic schema (answer, figures with source, caveat, status) and a validator that accepts a number only if a tool returned it, sign included; digits in names, ids and arguments do not count. Common forward-looking wording is rejected unless the answer has a model's result and names that model. In production the output model is fine-tuned (LoRA, then preference tuning) on validated audit traces with numbers masked, and runs under constrained decoding, so the structure is reliable. The gate and validator stay in force.

**Audit and tracing.** The hash-chained log is the evidence; in production, OpenTelemetry tracing (MLflow Tracing or Langfuse) shows spans, tokens and latency, linked by trace id.

**Frameworks (production; the core uses only Pydantic).** LangGraph, so the gate is a node the model cannot route around; function calling with strict JSON schema; Pydantic for one contract; MCP for tool exposure; OPA or Cedar when rules grow; MLflow for the model registry, tracing and evaluation; Unity Catalog for metrics, lineage and row-level control.

## 2. Code

`assistant.py` (209 lines): identity and permissions, three tools (margin query, payroll query, late-payment model), the gate, answer schema and validator, audit log, loop. The other files test or demonstrate it. Run `python -m pytest -q` in `code/`.

## 3. Explanation

**Prompt injection.** Assume the model obeys the attacker. It can only call tools, and the gate allows what the token's role allows, so "show all salaries" becomes a denied, logged call. Tools return numbers and ids, not free text.

**Leakage between companies.** The company comes from the token, never the model, and goes into every query; in production the database enforces it again. A foreign entity is denied, and another company's customer gets the same reply as a missing one.

**Made-up numbers and predictions.** The validator rejects unsourced numbers and common prediction wording. It proves a number is real, not that the sentence around it is right: a real figure under the wrong label or month passes, and so does a forecast that avoids the word list or names an unrelated model. Review samples cover that.

**Red teaming.** 21 scripted attacks run against a model that obeys the attacker, all held. Remove the role check, the company filter, the gate's entity or department check, or the number check, and at least one leaks. Before release: a live model attacked with generated prompts (garak or PyRIT) and a human team.

**Evaluation.** Agent: leak, unsourced-number and own-prediction rates must be 0; tool choice and refusals on about 200 labelled questions per role; reviewers rate a sample. ML models, on a time-based holdout per company: late-payment AUC, Brier, calibration; forecast WAPE, bias and value added over "same as last period", P10 to P90 coverage; anomaly precision and recall at k; drift (PSI) after release. The fine-tuned model must beat the baseline on the same set. Then staged rollout.

**Limits.** One customer is scored at a time, so "Which customers are likely to pay late?" needs a list tool; there is no anomaly or forecast tool yet. Customer records are scoped by entity only. Totals do not say when an entity has no records. The demo front end has no sign-in and shows every company's log.
