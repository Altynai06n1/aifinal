# Agent evaluation: tools vs no-tools baseline

- created_at: 2026-12-18T03:39:32+00:00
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
| Verdict accuracy (from answer text) | n/a |
| Verdict accuracy (guidance tool, diagnostic) | n/a |
| Tool recall | 1.000 (n=8) |
| Answers with all numbers grounded | 1.000 (n=7) |
| Key number recall | 1.000 (n=7) |
| Language match | 1.000 (n=8) |
| Mean LLM calls (steps) | 2.875 (n=8) |
| Mean tool calls | 1.500 (n=8) |
| Numbers grounded (all answered) | 1.000 (183/183) |
| Answered | 7/8 |
| Tool errors | 1 |

## Verdict accuracy by language

| Language | agent |
|---|---|
| ru | n/a |
| kk | n/a |
| en | n/a |

## Status counts

- agent: {'answered': 7, 'ungrounded': 1}

## Per question

| id | lang | type | system | status | verdict | ok | tools | grounded | ungrounded | lang ok |
|---|---|---|---|---|---|---|---|---|---|---|
| q09 | kk | forecast | agent | answered | ok | – | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q10 | en | forecast | agent | answered | ok | – | get_pm25_forecast | ✓ | – | ✓ |
| q11 | en | history | agent | answered | – | – | get_pm25_history | ✓ | – | ✓ |
| q12 | ru | history | agent | ungrounded | – | – | get_pm25_history | ✓ | – | ✓ |
| q13 | kk | history | agent | answered | ok | – | get_pm25_history, get_health_guidance | ✓ | – | ✓ |
| q14 | ru | history | agent | answered | – | – | get_pm25_history | ✓ | – | ✓ |
| q15 | en | weather | agent | answered | avoid | – | get_pm25_forecast, get_weather_outlook, get_health_guidance | ✓ | – | ✓ |
| q16 | ru | weather | agent | answered | – | – | get_weather_outlook | ✓ | – | ✓ |
