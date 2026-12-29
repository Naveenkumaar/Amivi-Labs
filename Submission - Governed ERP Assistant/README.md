# Governed ERP assistant: code

The core is `code/assistant.py` (200 lines). Everything else checks or demonstrates it.

| File | What it is |
|---|---|
| `code/assistant.py` | The core: identity (company, entities, departments), gate, three tools, validator, audit log, loop |
| `code/test_assistant.py`, `code/test_model_metrics.py` | 58 tests. 25 controls were removed one at a time in a copy; a test failed every time |
| `code/evaluate.py` | 14 golden questions with six scorers |
| `code/redteam.py` | 21 scripted attacks |
| `code/model_metrics.py` | Metrics for the ML models, with known-answer tests |
| `code/finetune_export.py` | Audit log to training data for the constrained-output fine-tune (numbers masked) |
| `code/offline_planner.py` | Scripted stand-in for the AI model |
| `app/` | Small web front end (Jinja2 and Bootstrap); `app/start.bat` |

Run inside `code/`: `python -m pytest -q`, `python evaluate.py`, `python redteam.py`. Install once: `pip install -r requirements.txt`. To see the screens, double-click `app/start.bat` and open http://127.0.0.1:8620/ (the page is served by that small Python program, so it cannot run from a browser upload).
