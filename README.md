# Customer support eval

Can a council of LLM judges tell how well a support agent did, and does it agree with what is already known about
the dialogue? This project generates synthetic support dialogues with a known ground truth, scores them with
LLM councils, and compares the two.

Solo project, 2026.

```mermaid
flowchart LR
    S[Seeded specification] --> G[LLM writes the dialogue] --> T[Transcript]
    S --> GT[Ground truth]
    T --> I[Intent<br/>4 judges] --> IA[Aggregator]
    T --> Q[Quality<br/>3 reviewers] --> QA[Aggregator]
    T --> C[Satisfaction<br/>2 reviewers] --> CA[Aggregator]
    T --> M[Mistakes<br/>1 detector] --> MF[Evidence filter]
    IA & QA & CA & MF --> R[Result row]
    R --> E[analyze.score]
    GT --> E
```

## Result

One run on 2026-02-28, **n = 10** dialogues. This is a worked example, not a benchmark. The results file does not
record the model; the default is `gpt-4o-mini`.
"Constant answer" is what you get by always giving the same label.

| Field | Metric | Council | Constant answer |
|---|---|---|---|
| Satisfaction | accuracy | 7/10 | 6/10 (always neutral) |
| Quality score, 1-5 | exact | 5/10 | 4/10 (always 4) |
| Quality score, 1-5 | within 1 | 10/10 | 10/10 (always 4) |
| Quality score, 1-5 | mean absolute error | 0.50 | 0.60 (always 4) |
| Any agent mistake | precision | 0/5 | - |
| Any agent mistake | recall | no cases | - |

- The council is barely ahead of a constant answer, and ten dialogues are too few to call that a difference.
- It reported a mistake in 5 dialogues (4 times `no_resolution`, once `unnecessary_escalation`) where the
  specification has none. Either the detector is too strict or the generated text drifted from its specification;
  without human labels the two cannot be told apart.
- Intent is not scored: the council writes an open label (`app_crash_issue`), the ground truth is one of five
  scenarios (`technical_issue`). `--details` prints them side by side.
- The ground truth is the specification the dialogue was generated from, not a human label.
- The judges read an earlier text of these ten dialogues, which was later generated again and overwritten. For
  example, the judge of `dlg_000002` mentions a password reset that the bundled text does not have. The topics match
  one to one and the labels depend only on the seed, so the labels are taken to be the same. New runs store a hash
  of the text, and the scorer warns when it differs.

## How it works

1. `generate.run` samples a specification from the seed (scenario, outcome, conflict, mistakes, hidden
   dissatisfaction), derives the labels from it and asks the model to write a matching dialogue.
2. `analyze.run` sends each transcript to three councils and a mistake detector, 13 calls per dialogue. In a council
   each judge looks from its own angle and an aggregator decides. All answers follow a Pydantic schema.
3. A mistake counts only if the detector names a transcript turn that exists.
4. `analyze.score` compares the results with the ground truth.

The label rules are in [docs/generation.md](docs/generation.md).

## Structure

```
analyze/run.py                 scores dialogues with the councils
analyze/score.py               compares the results with the ground truth
analyze/dataset.py             reads datasets, normalises roles
analyze/llm_council/           the councils, the mistake detector, the API engine
generate/run.py                builds a dataset
generate/config.py             distributions, mistake types and their mapping
generate/check_distributions.py  compares a dataset with the target distributions
shared/                        prompts and the client used for generation
datasets/, results/            bundled data
docs/generation.md             how the labels are made
tests/                         offline tests
```

## Run

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Demo without a key:

```bash
# Score the bundled sample analysis against the ground truth
python -m analyze.score --analysis results/analysis/sample_10.jsonl --dataset datasets/sample_10.jsonl --details

# Sample ten specifications; every message is the word "dummy", no model is called
python -m generate.run --n 10 --dummy_text --out datasets/dummy.jsonl --manifest results/generation/dummy.json

# Compare the bundled dataset with the target distributions
python -m generate.check_distributions
```

Full version, with `OPENAI_API_KEY` (and optionally `OPENAI_MODEL`) in the environment or in `.env`. These commands
make paid API calls:

```bash
python -m generate.run --n 20 --out datasets/my.jsonl --manifest results/generation/my.json
python -m analyze.run --dataset datasets/my.jsonl --output results/analysis/my.jsonl
python -m analyze.score --analysis results/analysis/my.jsonl --dataset datasets/my.jsonl
```

Each result is written as soon as it is ready. `--limit`, `--random-sample` and `--chat-index` score a part of a
dataset; `--help` lists the rest.

## Test

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use an offline stand-in for the model (`tests/fakes.py`) that returns canned answers.

## Data

All dialogues are synthetic, written by `gpt-4o-mini`; there are no real customers in them.
The 495 dialogues are also on Hugging Face:
[Gepe55o/customer-support-dialogues](https://huggingface.co/datasets/Gepe55o/customer-support-dialogues).

| File | What it is |
|---|---|
| `datasets/dataset_openai_500.jsonl` | 495 dialogues, seed 42. 500 were requested; 5 failed validation and are listed in the manifest |
| `results/generation/manifest_openai_500.json` | settings and label counts of that dataset |
| `datasets/sample_10.jsonl` | 10 dialogues, seed 43 |
| `results/analysis/sample_10.jsonl` | council results for the sample, see the note under Result |

In the 495 dialogues, 49 of 57 label shares are within 5 percentage points of their target
(`python -m generate.check_distributions`).

## Limits

- The councils were not run on the 495 dialogues, so there is no result on a larger sample.
- None of the ten sample dialogues has a mistake in its specification, so recall of mistakes is not measured.
- The sample results do not store hidden dissatisfaction signals; new runs do, and the scorer reports them.
- The model does not always keep the requested length: 129 of the 495 dialogues have more messages than asked, and 26
  of them exceed the range of their complexity level.

## License

MIT, see [LICENSE](LICENSE).
