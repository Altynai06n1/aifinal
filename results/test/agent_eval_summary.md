# Agent evaluation: tools vs no-tools baseline

- created_at: 2026-12-18T02:48:31+00:00
- model: nvidia/nemotron-3.5-lightning:free
- temperature: 0.0
- questions: agent_questions.jsonl
- world: fixture_world.json
- world_today: 2026-01-15
- n_questions: 1
- systems: agent

## Overall

| Metric | agent |
|---|---|
| Verdict accuracy (from answer text) | 0.000 (n=1) |
| Verdict accuracy (guidance tool, diagnostic) | 1.000 (n=1) |
| Tool recall | 1.000 (n=1) |
| Answers with all numbers grounded | 1.000 (n=1) |
| Key number recall | 0.000 (n=1) |
| Language match | 1.000 (n=1) |
| Mean LLM calls (steps) | 5.000 (n=1) |
| Mean tool calls | 3.000 (n=1) |
| Numbers grounded (all answered) | 1.000 (15/15) |
| Answered | 1/1 |
| Tool errors | 0 |

## Verdict accuracy by language

| Language | agent |
|---|---|
| ru | n/a |
| kk | n/a |
| en | 0.000 (n=1) |

## Status counts

- agent: {'answered': 1}

## Per question

| id | lang | type | system | status | verdict | ok | tools | grounded | ungrounded | lang ok |
|---|---|---|---|---|---|---|---|---|---|---|
| q01 | en | activity | agent | answered | reduce | ✗ | get_pm25_forecast, get_health_guidance, get_health_guidance | ✓ | – | ✓ |
