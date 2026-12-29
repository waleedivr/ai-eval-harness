# ai-eval-harness

Measure the quality of agent and model output instead of guessing. Define cases in JSON, run the
same cases against several models or prompt settings, and get a Markdown report with pass rates,
similarity, keyword recall, latency and estimated cost per provider.

Plain Python standard library. No API key needed to try it: two mock providers ship with it.

```bash
python3 -m evalharness run \
  --cases cases/sample_cases.json \
  --provider mock:good \
  --provider mock:degraded \
  --out report.md --json-out results.json
```

```
ranking (pass rate, then keyword recall, then similarity)
#  provider            pass    similarity  keywords   p50 ms      cost
1  mock-good          10/10        1.000     1.000      0.0  0.000000
2  mock-degraded       5/10        0.639     0.542      0.0  0.000000
```

## Why a harness

"Looks good to me" is not a measurement. When you change a prompt, upgrade a model, or add a tool
to an agent, three things go wrong quietly:

- a specific fact disappears from answers (the refund window, the price, the date),
- answers drift in wording until they say something subtly different,
- latency or cost doubles while quality stays flat.

A case file plus these metrics turns all three into a number you can compare before and after.

## Install

Python 3.10+, nothing else.

```bash
git clone https://github.com/waleedivr/ai-eval-harness.git
cd ai-eval-harness
python3 -m evalharness run --cases cases/sample_cases.json --provider mock:good
python3 -m unittest discover -s tests -t .      # 48 tests
```

## Case files

```json
{
  "suite": "support-agent-baseline",
  "cases": [
    {
      "id": "refund-window",
      "prompt": "How long do I have to return an item I bought last week?",
      "expected": "You can return any item within 30 days of delivery for a full refund.",
      "keywords": ["30 days", "refund", "original packaging"],
      "criteria": { "min_similarity": 0.45, "min_keyword_recall": 1.0 },
      "tags": ["policy", "returns"]
    }
  ]
}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `id` | yes | Unique within the file; appears in the report |
| `prompt` | yes | Exactly what the model or agent receives |
| `expected` | no | Reference answer; enables exact match, similarity and token F1 |
| `keywords` | no | Strings that must appear (prices, dates, policy terms); enables keyword recall |
| `criteria` | no | Per-case thresholds: `min_similarity`, `min_keyword_recall`, `must_include`, `exact`, `max_latency_ms` |
| `tags` | no | Filter with `--tag` to run a slice of the suite |
| anything else | no | Kept in `metadata`, e.g. `mock` outputs for the built-in mocks |

A case needs `expected`, `keywords`, or both. Duplicate ids, missing prompts and empty case lists
are rejected with a clear message, and `python3 -m evalharness validate --cases file.json` checks a
file without running anything.

The bundled suite has ten cases: English and Arabic, policy facts, shipping, warranty, an
out-of-scope legal question and a "we don't have that" honesty case.

## Metrics

| Metric | What it catches | How it is computed |
| --- | --- | --- |
| Exact match | Wrong format, extra words, changed wording | Normalized comparison: case, punctuation and whitespace ignored |
| Similarity | Answers that drift | `difflib.SequenceMatcher` ratio on normalized text, 0..1 |
| Token F1 | Missing or padded content | Harmonic mean of token precision and recall |
| Keyword recall | A missing number, date or policy term | Share of required keywords found in the answer |
| Latency | Slow prompts, retries, tool loops | Measured per call, reported as p50 and p95 |
| Cost | A model that is quietly expensive | Estimated tokens x the provider's per-1k prices |

A case passes when every check in its `criteria` passes. Defaults are `min_similarity: 0.5` and
`min_keyword_recall: 0.6`; a case can override both, add `must_include`, require an exact match, or
set a latency ceiling.

## Providers

| Spec | What it does |
| --- | --- |
| `mock:good` | Returns the case's reference answer. Proves the harness and the scoring, nothing about a model |
| `mock:degraded` | Deliberately weak: cuts answers short and drops the last keyword. Shows what a failing provider looks like |
| `mock:good@120` | Same as `mock:good` with 120 ms simulated latency, for testing latency reporting |
| `openai:<model>` | Any OpenAI-compatible `/chat/completions` endpoint, key read from `OPENAI_API_KEY` |
| `openai:<model>@<base-url>` | Same, pointed at Groq, Together, Ollama, vLLM or your own gateway |

```bash
export OPENAI_API_KEY=sk-...
python3 -m evalharness run --cases cases/sample_cases.json \
  --provider openai:gpt-4o-mini \
  --provider openai:llama-3.1-8b-instant@https://api.groq.com/openai/v1 \
  --out compare.md
```

Keys are never written to disk or into the report; they are read from the environment variable you
name. For anything else, wrap it in Python:

```python
from evalharness import CallableProvider, run_suite, load_cases, markdown_report

def my_agent(prompt, case):
    return call_my_agent(prompt)["text"]      # your code

suite, cases = load_cases("cases/sample_cases.json")
run = run_suite([CallableProvider(my_agent, name="my-agent")], cases, suite_name=suite)
print(markdown_report(run))
```

`CallableProvider` accepts a one-argument function `prompt -> str` or a two-argument
`(prompt, case) -> str`, so a case's metadata can steer the call.

## The report

`--out report.md` writes:

1. **Summary** - one row per provider: pass rate, exact match, similarity, token F1, keyword recall,
   p50/p95 latency, total estimated cost.
2. **Per-case results** - every case against every provider with its answer, so a diff is readable.
3. **Failures** - each failed case with the prompt, the expected answer, what it actually said, and
   the specific check that failed.

`--json-out results.json` writes the whole run (providers, summary, every metric, every answer) for
dashboards or a later comparison.

Exit code is `1` when any case fails, so it drops straight into CI:

```bash
python3 -m evalharness run --cases cases/sample_cases.json --provider openai:gpt-4o-mini --out report.md
```

Use `--allow-failures` when you want the report without failing the build.

## Layout

```
evalharness/
  cases.py       load and validate case files
  metrics.py     exact match, similarity, token F1, keyword recall, cost, criteria
  providers.py   mock, callable and OpenAI-compatible providers
  runner.py      run cases, aggregate, rank
  report.py      Markdown and JSON output
  cli.py         run / validate / providers
cases/
  sample_cases.json   10 bilingual support-agent cases
tests/                48 tests
```

## Tests

```bash
python3 -m unittest discover -s tests -t . -v
```

They cover: case validation (missing fields, duplicates, bad JSON), every metric including Arabic
keywords, threshold evaluation, both mock profiles, provider spec parsing, provider failures being
captured rather than crashing the run, aggregation and ranking, Markdown table shape, JSON round
trip, and every CLI path including exit codes.

## Honest limits

- Similarity and token F1 are lexical. A correct answer phrased differently scores lower than a
  wrong answer that copies the reference wording. That is why `keywords` and `must_include` exist:
  for facts that must survive paraphrase, check them explicitly.
- Mock providers measure the harness, not a model. A `mock:good` score of 10/10 means the scoring
  works, nothing more.
- Cost is an estimate from token counts and the prices you set; it is for comparison between
  providers, not for reconciling an invoice.
- Pass/fail thresholds are a judgement call. Set them from what a wrong answer would cost you, not
  from what makes the number look good.

## License

MIT - see [LICENSE](LICENSE).
