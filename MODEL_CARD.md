# Model card: Circumplex emotion classifiers

## Model details

- **Models:** (1) TF-IDF + one-vs-rest logistic regression; (2) BiLSTM with
  attention pooling, trained from scratch; (3) `roberta-base` with a linear
  28-way sigmoid head, both fully fine-tuned and with LoRA (r=8 on query/value).
- **Task:** multi-label classification of short English text into 27 emotions +
  neutral. Each label gets an independent probability. Per-class thresholds,
  tuned on the dev set, turn probabilities into labels.
- **Training code:** plain PyTorch loop in `src/circumplex/train.py` (no
  high-level trainer). Configs in `configs/`.
- **Version:** 0.1.

## Intended use

- Research and teaching: studying how text classifiers represent emotion, and
  comparing their errors with psychological theory.
- Aggregate, non-consequential analysis of public text where errors cost
  nothing, e.g. exploring a corpus.

## Out-of-scope uses (do not use for these)

- Any clinical, diagnostic, triage or mental-health screening purpose,
  including detecting depression, suicidality, distress or "cognitive
  distortions" in real people.
- Decisions about individuals: hiring, moderation penalties, insurance,
  education, law enforcement, surveillance.
- Profiling or tracking individual users over time.
- Languages other than English, or domains far from Reddit comments (clinical
  notes, legal text, long documents).

## Training data

- **GoEmotions** (Demszky et al., 2020), official "simplified" splits: 43,410
  train / 5,426 dev / 5,427 test Reddit comments before filtering, with labels kept when at least
  2 raters agreed. Names and religion terms are masked in the source data.
  Apache-2.0. Removing text seen in earlier splits leaves 43,410 training,
  5,377 development and 5,379 test comments.
- **Imbalance:** `neutral` appears in 32.8% of training examples, `grief` in
  0.2% (77 examples). The ratio between the most and least frequent label is
  about 185×.
- **RQ5 only:** thinking-traps data from Sharma et al. (2023), CC BY-NC-ND 4.0,
  used for research experiments only.

## Metrics

Primary: macro-F1 over the 28 labels on the test set, with per-class thresholds
tuned on dev. Also reported: micro-F1, per-class precision/recall/F1, Ekman-
and sentiment-level F1, expected calibration error, 95% bootstrap CIs, and
paired permutation tests between models.

| Kaggle model | Macro-F1 | Seed 42 bootstrap 95% CI |
|---|---:|---:|
| TF-IDF + LR | 0.463 | 0.446–0.479 |
| BiLSTM | 0.442 | 0.424–0.459 |
| RoBERTa LoRA | 0.527 ± 0.002 | 0.505–0.547 |
| RoBERTa full | 0.522 ± 0.003 | 0.499–0.536 |

The transformer averages and standard deviations use seeds 42–44. Intervals
resample test examples for seed 42 alone. The psychology analyses use the
fully fine-tuned seed-42 PyTorch model (macro-F1 **0.519**). Its
[INT8 browser export](browser_demo/benchmark.json) scored **0.516** on the
same cleaned test set with unchanged development thresholds. The original
unfiltered TF-IDF score was 0.471. The earlier CPU BiLSTM scored 0.437 on
cleaned data. See [all eight families](results/results_table.md) and the
[paired comparisons](results/paired.csv). The highest single-run result,
0.536 with positive weighting, also had a higher calibration error of 0.095.

Full seed 42 selected multiple labels on 40.6% of test comments, compared
with 15.5% in the annotations. Grief had only five positives and F1 of zero
for this model. Performance varies substantially by category.

## Example and deployment

For “Thank you so much, this made my day!” the seed-42 PyTorch model selected gratitude
(0.98967 against a 0.52 threshold). The trained BiLSTM also selected joy.
See [both traces](results/traces.txt). Neural inputs truncate at 64 tokens.
The demo accepts up to 1,000 characters. Avoid entering sensitive information.
The local Gradio demo also offers token attributions.

## Known biases and risks

- **Population:** Reddit users are not representative of the general population
  (commonly reported to skew young, male, US-based and English-speaking).
  Emotional expression, slang and sarcasm norms differ across communities, so
  accuracy will be uneven across dialects and groups. That unevenness is not
  measured here.
- **Rater bias:** labels come from a small pool of crowd raters (82 rater ids in
  the raw release). Their cultural reading of English Reddit text can differ
  from the authors' intent. The [dataset paper](https://aclanthology.org/2020.acl-main.372.pdf)
  describes native English speakers from India. Other communities may read the
  same comments differently.
- **Label noise:** many categories have low inter-rater agreement. The model
  learns these ambiguities and inconsistencies.
- **Sarcasm and context:** comments are judged without their thread, so sarcasm
  and replies are often misread (see `runs/*/errors.jsonl`).
    In a manual browser check, the INT8 RoBERTa full model (seed 42) labeled
    “oh great, another Monday” as **admiration**, missing a possible sarcastic
    reading. This example is separate from the cleaned test evaluation.
- **Rare emotions** (grief, pride, relief, nervousness) have few training
  examples and much less reliable predictions.

## Limitations

- Probabilities are calibrated only to the extent ECE shows, on this test
  distribution. They are not reliable confidence scores elsewhere.
- The demo uses illustrative coordinates and score-sized dots. Research probes
  use label-derived NRC targets. Neither measures the writer’s emotional state.
- Transfer to thinking-trap labels was inconsistent. These results do not
  validate a mental health application.
- Multi-seed variance for the transformer is reported where it was run. The
  BiLSTM and baseline are single-seed.
