# Agent evaluation: tools vs no-tools baseline

- created_at: 2026-12-18T04:56:24+00:00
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
| Verdict accuracy (from answer text) | 0.000 (n=1) |
| Verdict accuracy (guidance tool, diagnostic) | 1.000 (n=1) |
| Tool recall | 0.750 (n=6) |
| Answers with all numbers grounded | 1.000 (n=6) |
| Key number recall | 0.700 (n=5) |
| Language match | 1.000 (n=8) |
| Mean LLM calls (steps) | 3.625 (n=8) |
| Mean tool calls | 2.250 (n=8) |
| Numbers grounded (all answered) | 1.000 (92/92) |
| Answered | 6/8 |
| Tool errors | 0 |

## Verdict accuracy by language

| Language | agent |
|---|---|
| ru | 0.000 (n=1) |
| kk | n/a |
| en | n/a |

## Status counts

- agent: {'answered': 6, 'ungrounded': 2}

## Per question

| id | lang | type | system | status | verdict | ok | tools | grounded | ungrounded | lang ok |
|---|---|---|---|---|---|---|---|---|---|---|
| q17 | kk | weather | agent | answered | – | – | get_weather_outlook | ✓ | – | ✓ |
| q18 | en | comparison | agent | answered | – | – | get_pm25_forecast, get_pm25_history | ✓ | – | ✓ |
| q19 | ru | comparison | agent | answered | avoid | ✗ | get_pm25_forecast, get_health_guidance, get_health_guidance, get_health_guidance, get_health_guidance | ✓ | – | ✓ |
| q20 | kk | comparison | agent | answered | ok | – | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q21 | kk | comparison | agent | answered | ok | – | get_pm25_forecast, get_health_guidance, get_pm25_history | ✓ | – | ✓ |
| q22 | en | out_of_range | agent | ungrounded | – | – | get_pm25_forecast | ✓ | – | ✓ |
| q23 | ru | out_of_range | agent | ungrounded | – | – | – | ✓ | – | ✓ |
| q24 | kk | out_of_range | agent | answered | ok | – | get_pm25_forecast, get_health_guidance, get_health_guidance, get_weather_outlook | ✓ | – | ✓ |
