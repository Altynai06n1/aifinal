# Agent evaluation: tools vs no-tools baseline

- created_at: 2026-12-18T03:04:17+00:00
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
| Verdict accuracy (from answer text) | 0.000 (n=1) |
| Verdict accuracy (guidance tool, diagnostic) | 0.000 (n=1) |
| Tool recall | 0.000 (n=10) |
| Answers with all numbers grounded | 0.636 (n=11) |
| Key number recall | 0.000 (n=9) |
| Language match | 0.417 (n=12) |
| Mean LLM calls (steps) | 1.000 (n=12) |
| Mean tool calls | 0.000 (n=12) |
| Numbers grounded (all answered) | 0.705 (98/139) |
| Answered | 11/12 |
| Tool errors | 0 |

## Verdict accuracy by language

| Language | baseline |
|---|---|
| ru | 0.000 (n=1) |
| kk | n/a |
| en | n/a |

## Status counts

- baseline: {'answered': 11, 'empty_reply': 1}

## Per question

| id | lang | type | system | status | verdict | ok | tools | grounded | ungrounded | lang ok |
|---|---|---|---|---|---|---|---|---|---|---|
| q13 | kk | history | baseline | answered | – | – | – | ✓ | – | ✗ |
| q14 | ru | history | baseline | answered | – | – | – | ✓ | – | ✗ |
| q15 | en | weather | baseline | answered | – | – | – | ✓ | – | ✓ |
| q16 | ru | weather | baseline | answered | – | – | – | ✓ | – | ✗ |
| q17 | kk | weather | baseline | answered | – | – | – | ✗ | 5.2, 7.1, 9.4 | ✓ |
| q18 | en | comparison | baseline | empty_reply | – | – | – | ✓ | – | ✓ |
| q19 | ru | comparison | baseline | answered | – | ✗ | – | ✓ | – | ✗ |
| q20 | kk | comparison | baseline | answered | – | – | – | ✓ | – | ✗ |
| q21 | kk | comparison | baseline | answered | ok | – | – | ✓ | – | ✓ |
| q22 | en | out_of_range | baseline | answered | ok | – | – | ✗ | 32, 58, 41, 78, 28, 55, 53, 101, 36, 71, 68, 126, 46 | ✓ |
| q23 | ru | out_of_range | baseline | answered | – | – | – | ✗ | 2025-12-01 | ✗ |
| q24 | kk | out_of_range | baseline | answered | ok | – | – | ✗ | 2024-07-30, 2024-07-31, 2024-08-01, 2024-08-02, 32, 58, 25, 40, 45, 85, 38, 52, 102, 44, 60, 70, 30, 46, 50, 12.1, 100, 35.4, 150, 55.4 | ✗ |
