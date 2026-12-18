# Agent evaluation: tools vs no-tools baseline

- created_at: 2026-12-18T03:28:37+00:00
- model: nvidia/nemotron-3.5-lightning:free
- temperature: 0.0
- questions: agent_questions.jsonl
- world: fixture_world.json
- world_today: 2026-01-15
- n_questions: 8
- systems: agent

## Overall

| Metric | agent |
|---|---|
| Verdict accuracy (from answer text) | 0.667 (n=6) |
| Verdict accuracy (guidance tool, diagnostic) | 1.000 (n=6) |
| Tool recall | 1.000 (n=8) |
| Answers with all numbers grounded | 1.000 (n=6) |
| Key number recall | 0.667 (n=8) |
| Language match | 1.000 (n=8) |
| Mean LLM calls (steps) | 2.875 (n=8) |
| Mean tool calls | 1.750 (n=8) |
| Numbers grounded (all answered) | 1.000 (62/62) |
| Answered | 6/8 |
| Tool errors | 0 |

## Verdict accuracy by language

| Language | agent |
|---|---|
| ru | 0.500 (n=2) |
| kk | 0.500 (n=2) |
| en | 1.000 (n=2) |

## Status counts

- agent: {'answered': 6, 'empty_reply': 1, 'ungrounded': 1}

## Per question

| id | lang | type | system | status | verdict | ok | tools | grounded | ungrounded | lang ok |
|---|---|---|---|---|---|---|---|---|---|---|
| q01 | en | activity | agent | answered | avoid | ✓ | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q02 | ru | activity | agent | answered | – | ✗ | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q03 | kk | activity | agent | empty_reply | – | ✗ | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q04 | en | activity | agent | answered | ok | ✓ | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q05 | ru | activity | agent | answered | avoid | ✓ | get_health_guidance | ✓ | – | ✓ |
| q06 | kk | activity | agent | answered | avoid | ✓ | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q07 | en | forecast | agent | ungrounded | – | – | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q08 | ru | forecast | agent | answered | – | – | get_pm25_forecast | ✓ | – | ✓ |
