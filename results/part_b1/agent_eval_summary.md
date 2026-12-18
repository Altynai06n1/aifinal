# Agent evaluation: tools vs no-tools baseline

- created_at: 2026-12-18T02:52:47+00:00
- model: nvidia/nemotron-3.5-lightning:free
- temperature: 0.0
- questions: agent_questions.jsonl
- world: fixture_world.json
- world_today: 2026-01-15
- n_questions: 12
- systems: baseline

## Overall

| Metric | baseline |
|---|---|
| Verdict accuracy (from answer text) | 0.167 (n=6) |
| Verdict accuracy (guidance tool, diagnostic) | 0.000 (n=6) |
| Tool recall | 0.000 (n=12) |
| Answers with all numbers grounded | 0.667 (n=12) |
| Key number recall | 0.000 (n=11) |
| Language match | 0.417 (n=12) |
| Mean LLM calls (steps) | 1.000 (n=12) |
| Mean tool calls | 0.000 (n=12) |
| Numbers grounded (all answered) | 0.544 (31/57) |
| Answered | 12/12 |
| Tool errors | 0 |

## Verdict accuracy by language

| Language | baseline |
|---|---|
| ru | 0.000 (n=2) |
| kk | 0.000 (n=2) |
| en | 0.500 (n=2) |

## Status counts

- baseline: {'answered': 12}

## Per question

| id | lang | type | system | status | verdict | ok | tools | grounded | ungrounded | lang ok |
|---|---|---|---|---|---|---|---|---|---|---|
| q01 | en | activity | baseline | answered | ok | ✗ | – | ✗ | 2024-06-10, 2024-06-11, 2024-06-12, 2024-06-13, 38, 78, 25, 52, 45, 88, 30, 62, 102, 68, 60, 115 | ✓ |
| q02 | ru | activity | baseline | answered | – | ✗ | – | ✓ | – | ✗ |
| q03 | kk | activity | baseline | answered | – | ✗ | – | ✓ | – | ✗ |
| q04 | en | activity | baseline | answered | ok | ✓ | – | ✗ | 32, 18, 52, 62 | ✓ |
| q05 | ru | activity | baseline | answered | – | ✗ | – | ✓ | – | ✗ |
| q06 | kk | activity | baseline | answered | – | ✗ | – | ✓ | – | ✗ |
| q07 | en | forecast | baseline | answered | – | – | – | ✓ | – | ✓ |
| q08 | ru | forecast | baseline | answered | – | – | – | ✗ | 2024-06-15, 32, 58, 22, 44 | ✗ |
| q09 | kk | forecast | baseline | answered | – | – | – | ✓ | – | ✗ |
| q10 | en | forecast | baseline | answered | – | – | – | ✓ | – | ✓ |
| q11 | en | history | baseline | answered | – | – | – | ✓ | – | ✓ |
| q12 | ru | history | baseline | answered | – | – | – | ✗ | 2024-01-05 | ✗ |
