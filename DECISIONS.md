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

**Decision 5 by Massimbay Altynai. Logs: agent-logs/06-agent-tools.txt, agent-logs/08-agent-loop.txt.**
We decided that the advice ("ok", "reduce" or "avoid") should not depend on how the LLM feels about
the question. Instead, a fixed tool looks at the air quality category and returns the same advice
every time, based on US EPA and AirNow messages, and the LLM only has to pass it on. This also gives
the evaluation a clear correct answer. To keep a small model from making things up, the agent may
call the LLM at most six times per question, and every number in the final answer must appear in a
tool result; otherwise the agent refuses politely instead of guessing. The forecast tool always
starts from yesterday, so it never sees the answer it is supposed to predict.

**Decision 6 by Massimbay Altynai. Log: agent-logs/07-agent-provider-prompts.txt.**
Almaty residents ask in Russian, Kazakh or English, so the assistant always replies in the language
of the question. We recognise Kazakh by its own letters (ә, ғ, қ, ң, ө, ұ, ү, һ, і), which is simple
and works offline. Its weakness is that a short Kazakh question written without these letters is
taken for Russian. We also made the connection to the LLM tolerant of small format differences,
because some free and local models send tool arguments in a slightly different form. The fixed
Kazakh and Russian replies were written with the agent's help and still need a check by a native speaker.

**Decision 7 by Massimbay Altynai. Log: agent-logs/11-cli.txt.**
We decided that every step of the project should be run with one command line tool,
"python -m airq", with 6 commands: fetch, train, eval-forecast, forecast, ask and eval-agent.
Our plan says that every number in results/ must come from such a command, so anyone can
repeat our work from scratch. The CLI itself contains no formulas: each command only calls
the code that already exists. For example, "forecast" uses the agent's own forecast tool,
so the CLI, the agent and the app always show the same numbers. While building it, there 
were 2 problems noticed by the agent, the start date for downloading data was read before the 
.env was loaded, and on Windows symbols such as µ and ³ turned into question marks in the output.
Already fixed.

**Decision 8 by Ualkan Serik. Logs: agent-logs/09-eval-dataset.txt, agent-logs/10-agent-eval.txt.**
To measure whether the agent really helps, we needed a test that gives the same correct answers
every time. Real air quality changes every day, so we created a fixed "world" in which today is
always 15 January 2026, and wrote 24 questions about it: eight in Russian, eight in Kazakh and eight
in English. Each question is asked twice, once to the agent with its tools and once to the same LLM
without any tools. Since the model is the same in both cases, any difference between the two shows
the real value of the tools.

**Decision 9 by Ualkan Serik. Log: agent-logs/13-merge-eval.txt.**
Running the evaluation for free turned out to be harder than expected. The first free model we chose
was removed from OpenRouter in the middle of our run, the next one Gemma kept calling the tools in
a loop and never gave an answer, and a local model in Ollama was far too slow on our 8 GB laptop.
We finally used nvidia/nemotron-3.5-lightning:free for both systems. A free key allows only 50
requests per day, while a full run needs more than a hundred, so we split the evaluation into five
parts on the three team members' keys. Each part was saved in its own folder, and we added a
"--merge" command that joins them and checks that no question is missing or counted twice.

**Decision 10 by Ualkan Serik. File: results/agent_eval_summary.md.**
The results show clearly what the tools add. With tools, every number in the answers comes from
real data, while without tools only 66% do, because the model invents dates and PM2.5 values. With
tools the answer is also always in the right language, compared with 42% without them. The advice
was correct in 4 of 7 cases with tools and in 1 of 7 without, but only seven questions ask for
advice, so we treat this number as a rough sign rather than a firm result. The tool itself gave the
right advice in all seven cases, which means the weak part is the small model repeating it in words.
The number check is sometimes too strict and blocks harmless numbers such as dates and years
(4 of 24 answers). 

