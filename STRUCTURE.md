# Structure — agent-regression-harness

CI gate for agent quality. Turns "is the agent getting worse?" into a build-blocking number.

## Module map
| File | Role | Key symbols |
|---|---|---|
| `cases.py` | 200 golden cases over 6 scenarios, smoke set, badcase backflow | `SCENARIOS`, `FAILURE_MODES`, `Store`, `generate_golden_cases`, `make_smoke_cases`, `backflow_badcases` |
| `cassette.py` | Record/replay of LLM calls; v1 vs v2 prompts | `VERSIONS`, `record_calls`, `live_call`, `Cassette`, `build_prompt` |
| `metrics.py` | Per-scenario macro-F1, worst recall, 3-run median, taxonomy diff | `confusion_matrix`, `macro_f1`, `summarize`, `aggregate_three_rounds`, `taxonomy_comparison`, `TOLERANCE_PP` |
| `gate.py` | Hard gate, cost/latency budgets, shadow traffic | `evaluate_gate`, `enforce`, `shadow_traffic`, `TOKEN_BUDGET_RATIO`, `LATENCY_BUDGET_RATIO` |
| `run.py` | Orchestrator; simulates "fixed A, broke B" | `replay_all`, `main` |

## Execution flow (`python run.py`)
```
cases.generate_golden_cases (Store/sqlite)
  -> cassette.record_calls(v1), record_calls(v2) + smoke
  -> metrics.aggregate_three_rounds (3 runs, median, 3pp tolerance)
  -> metrics.taxonomy_comparison (5 failure modes, version diff)
  -> gate.evaluate_gate -> gate.enforce (FAIL if any group recall drops >3pp)
  -> gate.shadow_traffic (3 days, diff-only)
  -> results/metrics.json, build_history.jsonl
```

## Data flow
cases -> recorded calls -> replayed records -> per-scenario metrics -> gate verdict.

## Engineering invariants
- No single overall accuracy is reported; metrics are per-scenario with worst-group recall.
- Any group recall drop >3pp, or token/P95 over budget, returns FAIL (not just a warning).
- Replay is deterministic and ~446x faster than live calls; a 20-case live smoke set compensates for replay drift.
- Failure taxonomy is exhaustive: retrieval miss / wrong citation / format / missed escalation / policy misunderstanding.
