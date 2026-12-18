DECISIONS

**Decision 1 by Massimbay Altynai. Log: agent-logs/01-setup-skeleton.md.txt.**
Process and tools
Claude Code (paid, Claude Pro) writes and runs the code. The assistant inside the product talks to any OpenAI-compatible endpoint, configured only in .env. Because these are different roles. The coding agent needs to plan, edit many files and run tests; the product needs a cheap model per question. One OpenAI-compatible client lets us switch between OpenRouter, Anthropic and Ollama without code changes.
We wrote the rules and patterns first so that every session follows the same structure and limits, because the agent does not remember previous sessions.                                                                       

**Decision 2 by Aitmukhanbet Yerassyl. Log: agent-logs/04-model.txt.**
Data and forecast model  
We took hourly PM2.5 for Almaty from the free Open-Meteo Air Quality API which uses CAMS model. 
It is free, needs no key, and has full history for Almaty since 2023.
We turned hours into a daily average only if a day has at least 18 hours of data and
forecast shows 4 days (today and 3 days ahead). 
For each day we train 3 models: a low estimate (q10), a middle estimate (q50) and a high estimate (q90).
One model per day, so a mistake for tomorrow does not spread to the next days.
Low and high estimates give the user a range.

**Decision 3 by Aitmukhanbet Yerassyl. Log: agent-logs/05-eval.txt.**
We tested on the last 2 years. For each day we trained only on earlier data
and compared the forecast with reality and with a simple rule: "same as yesterday".
As a result, our model is better for every day ahead: its error is 20% smaller for today
and about 30% smaller for 1–3 days ahead. For tomorrow the 95% confidence interval of the gain
is 1.36–2.09 µg/m³, above zero, so the improvement is not random. It helps most in winter.

**Decision 4 by Aitmukhanbet Yerassyl. Logs: agent-logs/02-aqi.txt, agent-logs/03-data.txt.**
Tests caught two problems. The agent wrote a wrong expected value in a test
(AQI 56 instead of 55), and a test found a real bug where a whole number became a decimal.
Both were fixed.
