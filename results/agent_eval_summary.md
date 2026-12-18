# Agent evaluation: tools vs no-tools baseline

- created_at: 2026-12-18T05:11:57+00:00
- model: nvidia/nemotron-3.5-lightning:free
- temperature: 0.0
- questions: agent_questions.jsonl
- world: fixture_world.json
- world_today: 2026-01-15
- n_questions: 24
- systems: agent, baseline
- merged_from: part_a1, part_a2, part_a3, part_b1, part_b2

## Overall

| Metric | agent | baseline |
|---|---|---|
| Verdict accuracy (from answer text) | 0.571 (n=7) | 0.143 (n=7) |
| Verdict accuracy (guidance tool, diagnostic) | 1.000 (n=7) | 0.000 (n=7) |
| Tool recall | 0.932 (n=22) | 0.000 (n=22) |
| Answers with all numbers grounded | 1.000 (n=19) | 0.652 (n=23) |
| Key number recall | 0.792 (n=20) | 0.000 (n=20) |
| Language match | 1.000 (n=24) | 0.417 (n=24) |
| Mean LLM calls (steps) | 3.125 (n=24) | 1.000 (n=24) |
| Mean tool calls | 1.833 (n=24) | 0.000 (n=24) |
| Numbers grounded (all answered) | 1.000 (337/337) | 0.658 (129/196) |
| Answered | 19/24 | 23/24 |
| Tool errors | 1 | 0 |

## Verdict accuracy by language

| Language | agent | baseline |
|---|---|---|
| ru | 0.333 (n=3) | 0.000 (n=3) |
| kk | 0.500 (n=2) | 0.000 (n=2) |
| en | 1.000 (n=2) | 0.500 (n=2) |

## Status counts

- agent: {'answered': 19, 'empty_reply': 1, 'ungrounded': 4}
- baseline: {'answered': 23, 'empty_reply': 1}

## Per question

| id | lang | type | system | status | verdict | ok | tools | grounded | ungrounded | lang ok |
|---|---|---|---|---|---|---|---|---|---|---|
| q01 | en | activity | agent | answered | avoid | ✓ | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q01 | en | activity | baseline | answered | ok | ✗ | – | ✗ | 2024-06-10, 2024-06-11, 2024-06-12, 2024-06-13, 38, 78, 25, 52, 45, 88, 30, 62, 102, 68, 60, 115 | ✓ |
| q02 | ru | activity | agent | answered | – | ✗ | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q02 | ru | activity | baseline | answered | – | ✗ | – | ✓ | – | ✗ |
| q03 | kk | activity | agent | empty_reply | – | ✗ | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q03 | kk | activity | baseline | answered | – | ✗ | – | ✓ | – | ✗ |
| q04 | en | activity | agent | answered | ok | ✓ | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q04 | en | activity | baseline | answered | ok | ✓ | – | ✗ | 32, 18, 52, 62 | ✓ |
| q05 | ru | activity | agent | answered | avoid | ✓ | get_health_guidance | ✓ | – | ✓ |
| q05 | ru | activity | baseline | answered | – | ✗ | – | ✓ | – | ✗ |
| q06 | kk | activity | agent | answered | avoid | ✓ | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q06 | kk | activity | baseline | answered | – | ✗ | – | ✓ | – | ✗ |
| q07 | en | forecast | agent | ungrounded | – | – | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q07 | en | forecast | baseline | answered | – | – | – | ✓ | – | ✓ |
| q08 | ru | forecast | agent | answered | – | – | get_pm25_forecast | ✓ | – | ✓ |
| q08 | ru | forecast | baseline | answered | – | – | – | ✗ | 2024-06-15, 32, 58, 22, 44 | ✗ |
| q09 | kk | forecast | agent | answered | ok | – | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q09 | kk | forecast | baseline | answered | – | – | – | ✓ | – | ✗ |
| q10 | en | forecast | agent | answered | ok | – | get_pm25_forecast | ✓ | – | ✓ |
| q10 | en | forecast | baseline | answered | – | – | – | ✓ | – | ✓ |
| q11 | en | history | agent | answered | – | – | get_pm25_history | ✓ | – | ✓ |
| q11 | en | history | baseline | answered | – | – | – | ✓ | – | ✓ |
| q12 | ru | history | agent | ungrounded | – | – | get_pm25_history | ✓ | – | ✓ |
| q12 | ru | history | baseline | answered | – | – | – | ✗ | 2024-01-05 | ✗ |
| q13 | kk | history | agent | answered | ok | – | get_pm25_history, get_health_guidance | ✓ | – | ✓ |
| q13 | kk | history | baseline | answered | – | – | – | ✓ | – | ✗ |
| q14 | ru | history | agent | answered | – | – | get_pm25_history | ✓ | – | ✓ |
| q14 | ru | history | baseline | answered | – | – | – | ✓ | – | ✗ |
| q15 | en | weather | agent | answered | avoid | – | get_pm25_forecast, get_weather_outlook, get_health_guidance | ✓ | – | ✓ |
| q15 | en | weather | baseline | answered | – | – | – | ✓ | – | ✓ |
| q16 | ru | weather | agent | answered | – | – | get_weather_outlook | ✓ | – | ✓ |
| q16 | ru | weather | baseline | answered | – | – | – | ✓ | – | ✗ |
| q17 | kk | weather | agent | answered | – | – | get_weather_outlook | ✓ | – | ✓ |
| q17 | kk | weather | baseline | answered | – | – | – | ✗ | 5.2, 7.1, 9.4 | ✓ |
| q18 | en | comparison | agent | answered | – | – | get_pm25_forecast, get_pm25_history | ✓ | – | ✓ |
| q18 | en | comparison | baseline | empty_reply | – | – | – | ✓ | – | ✓ |
| q19 | ru | comparison | agent | answered | avoid | ✗ | get_pm25_forecast, get_health_guidance, get_health_guidance, get_health_guidance, get_health_guidance | ✓ | – | ✓ |
| q19 | ru | comparison | baseline | answered | – | ✗ | – | ✓ | – | ✗ |
| q20 | kk | comparison | agent | answered | ok | – | get_pm25_forecast, get_health_guidance | ✓ | – | ✓ |
| q20 | kk | comparison | baseline | answered | – | – | – | ✓ | – | ✗ |
| q21 | kk | comparison | agent | answered | ok | – | get_pm25_forecast, get_health_guidance, get_pm25_history | ✓ | – | ✓ |
| q21 | kk | comparison | baseline | answered | ok | – | – | ✓ | – | ✓ |
| q22 | en | out_of_range | agent | ungrounded | – | – | get_pm25_forecast | ✓ | – | ✓ |
| q22 | en | out_of_range | baseline | answered | ok | – | – | ✗ | 32, 58, 41, 78, 28, 55, 53, 101, 36, 71, 68, 126, 46 | ✓ |
| q23 | ru | out_of_range | agent | ungrounded | – | – | – | ✓ | – | ✓ |
| q23 | ru | out_of_range | baseline | answered | – | – | – | ✗ | 2025-12-01 | ✗ |
| q24 | kk | out_of_range | agent | answered | ok | – | get_pm25_forecast, get_health_guidance, get_health_guidance, get_weather_outlook | ✓ | – | ✓ |
| q24 | kk | out_of_range | baseline | answered | ok | – | – | ✗ | 2024-07-30, 2024-07-31, 2024-08-01, 2024-08-02, 32, 58, 25, 40, 45, 85, 38, 52, 102, 44, 60, 70, 30, 46, 50, 12.1, 100, 35.4, 150, 55.4 | ✗ |
