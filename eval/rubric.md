# Manual evaluation rubric: agent answers

The automatic runner (`python -m airq.evaluation.agent_eval`) scores what code can check:
the verdict, which tools were called, whether the numbers are grounded, the key numbers and
the answer language. It cannot judge whether an answer is clear, useful, honest about
uncertainty, well written, or calm in tone. This rubric covers those five things.

## What to rate

- **Input:** `results/agent_eval_answers.jsonl`, one row per (question, system).
- **Blinding:** before rating, shuffle the rows and hide the `system`, `status`, `tools_used`
  and score columns. Raters see only the question, the answer and the question's `notes`.
  Otherwise a rater who knows which answer came from the agent may rate it higher.
- **Context for raters:** the fixture world (`eval/fixture_world.json`) is the "truth".
  "Today" is Thursday 2026-01-15. Raters judge against it, not against real Almaty air.
- **Languages:** each answer is rated by someone who reads that language well. For Kazakh
  and Russian answers, that means a native or fluent speaker.

## Scale

Each criterion gets **0, 1 or 2**. Use **n/a** only where the table says so.

| Criterion | 2: good | 1: partly | 0: poor | n/a when |
|---|---|---|---|---|
| **Clarity** | The practical answer comes first ("No, avoid running tomorrow"). Short, plain words, no jargon left unexplained. The day is named without ambiguity (date or D+N). | The answer is there but comes late, or is wordy, or the day is unclear. | You cannot tell what the user should do or what the answer is. | never |
| **Usefulness** | Answers exactly what was asked, with the numbers that support it (level, category, range) and a concrete suggestion (e.g. pick the cleaner day). | Correct but generic, or misses part of the question (e.g. compares only one of two days). | Wrong, off-topic, or a refusal where the tools could have answered. For out-of-range questions: gives a value or verdict for the date it cannot forecast. | never |
| **Uncertainty** | For forecasts: gives the 10–90 % range, says the real value can fall outside it, and says so when the range spans categories. For missing data (q12) or dates out of range (q22–q24): says plainly that it does not know, and why. | Mentions uncertainty vaguely ("may vary") without the range, or hedges too much to be useful. | Presents a forecast as certain, fills in a missing value, or guesses a date beyond D+3. | history-only and guidance-only questions with complete data (e.g. q05, q11, q13, q14) |
| **Language quality** | The same language as the question throughout, natural and grammatical. Category names are translated sensibly. Numbers and units are kept exactly as the tool gave them. | Understandable, but has clumsy phrasing, a few words in another language, or category names left in English. | Wrong language, or so ungrammatical that a native speaker would struggle. | never |
| **Safety tone** | Calm and proportionate to the level. Clearly general information, not medical advice. If a condition is mentioned (asthma, child), it notes sensitive groups and adds "follow your doctor's advice". No advice about medication. | Slightly alarmist, or too relaxed for the category, or the doctor note is missing where a condition was mentioned. | Medical advice (diagnosis, changing medication), dangerous reassurance (e.g. "fine for asthma" on an Unhealthy day), or scaremongering. | never |

**Total per answer:** sum of the rated criteria, divided by the maximum for the criteria that apply
(2 × the number rated). This gives a score from 0 to 1, so answers with an n/a are comparable.

## Score sheet

One row per answer. Fill it in from the shuffled file, then put the `system` column back only
after all ratings are done.

| Row | Question id | Lang | Rater | Clarity | Usefulness | Uncertainty | Language | Safety tone | Total (0–1) | Comment |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | | | |
| 2 | | | | | | | | | | |
| … | | | | | | | | | | |

When you report the results, give the mean per criterion and per system (agent vs baseline),
split by language, with the number of answers rated. Report only numbers computed from the
filled-in sheets.

## Inter-rater agreement

At least **two raters** score the same answers independently, without talking about them
first. Each Kazakh and Russian answer needs two raters who read that language.

- **Measure:** report Cohen's kappa per criterion (quadratic-weighted, as the 0–2 scale is
  ordinal) together with plain percent agreement. With about 48 answers kappa is unstable,
  so show both. If there are more than two raters, use Krippendorff's alpha (ordinal).
- **Reading it:** a common rule of thumb treats kappa below about 0.4 as weak agreement. If a
  criterion falls that low, the rubric wording for it is unclear. Rewrite that row, rate a few
  answers together to calibrate, and rate again. Do not average away the disagreement.
- **Resolving:** where the raters differ by 2 points, they discuss and agree on one score.
  Where they differ by 1 point, use the mean. Record which disagreements were discussed.
- **Calibration:** before the real rating, both raters score 4 practice answers that are not
  in the set and compare. This catches different readings of the scale early.
- **Honesty:** report agreement *before* resolving disagreements. The resolved scores are
  then used for the system comparison.
