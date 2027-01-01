# Circumplex

**Do emotion classifiers organise feelings the way psychology says people do?**
Circumplex trains three tiers of models on GoEmotions (58k Reddit comments, 27
emotions + neutral, multi-label): TF-IDF + logistic regression, a BiLSTM written
from scratch, and RoBERTa-base (full fine-tuning and LoRA). Every neural model
uses one hand-written PyTorch training loop. The trained models are then used
as research instruments. Do their mistakes follow distance in Russell's
valence/arousal circumplex? Does their embedding space rediscover valence and
arousal without being told about them? Do they keep the mixed emotions humans
label, or collapse to one? Does emotion knowledge transfer to detecting CBT
"thinking traps"?

> **Not a mental-health tool.** This is a research and learning project. Its models
> guess which labels Reddit annotators might apply to short English comments.
> They must not be used to assess, diagnose or make decisions about anyone.

**RoBERTa improved emotion classification. Its errors also resembled human disagreements.**
Across three seeds, rank-8 LoRA scored **0.527** macro-F1 with 316,444 trainable
parameters. Full fine-tuning scored **0.522** with 124,076,572. The paired tests
could not distinguish the two reliably. Emotion training showed no consistent
benefit on a separate thinking-trap dataset.

[Live demo](https://huggingface.co/spaces/Kufio/circumplex) · [Model card](MODEL_CARD.md) · [Worked examples](LEARNING.md) · [All results](results/README.md) · [Run locally](#try-the-model)

## RQ1. Which models improved classification?

Each model scores 27 emotions and neutral independently. The primary metric is
macro-F1, which gives every label equal weight. Thresholds were selected per
label on development data. The main comparison uses **5,379 cleaned test comments**.

| Model | Macro-F1 | Micro-F1 | Trainable parameters | Training time |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 0.463 | 0.556 | 4,079,852 | 0.8 min CPU |
| BiLSTM with attention | 0.442 | 0.549 | 5,513,516 | 1.4 min T4 |
| RoBERTa, full | 0.522 ± 0.003 | 0.603 | 124,076,572 | 10.3 min T4 |
| RoBERTa, LoRA rank 8 | 0.527 ± 0.002 | 0.602 | 316,444 | 9.0 min T4 |

Transformer rows show means across seeds 42, 43 and 44 with sample standard
deviation for macro-F1. The baselines each have one Kaggle run. LoRA used
roughly 392 times fewer trainable parameters, but each forward pass still ran
the full encoder. [All models and ablations](results/results_table.md)

![Performance across model families](results/figures/performance.png)

At seed 42, full fine-tuning beat TF-IDF by **0.056** macro-F1 (paired 95% bootstrap
interval 0.041 to 0.071) and BiLSTM by **0.076** (0.060 to 0.092). LoRA scored
higher than full fine-tuning in all three runs, but each paired interval included
zero. The [12 paired comparisons](results/paired.csv) use 1,000 bootstrap resamples
and 10,000 two-sided random swaps of predictions within comments. The p-values
are unadjusted. These intervals describe test-sample uncertainty for individual runs.

**Where the gain came from.** At seed 42, full fine-tuning improved caring from
0.255 to 0.433 F1 and relief from 0.093 to 0.333 versus TF-IDF. Realization fell
from 0.338 to 0.229. Both scored zero on grief, with only five positive examples.
[Per-label scores for all 12 runs](results/per_label.csv)

**Ablations.** Positive weighting reached the highest single-run macro-F1 (0.536),
followed by focal loss (0.532). Their calibration errors rose to 0.095 and 0.078
from the full model’s 0.004 at seed 42. Max pooling scored 0.450 on BiLSTM.
LoRA rank 16 with broader attention targets scored 0.524. That comparison changes
two settings at once. All four paired intervals included zero. The analyses below
use the planned full seed-42 model throughout.

### Original and cleaned benchmarks

| Evaluation | Test size | TF-IDF macro-F1 |
|---|---:|---:|
| [Original split](runs/original.json) | 5,427 | 0.471 |
| Remove only training text matches | 5,385 | 0.463 |
| Remove training and development matches, tune on cleaned dev | 5,379 | 0.463 |

Training retained 43,410 rows. Case folding and whitespace normalization excluded
49 development rows and 48 test rows. The [audit](results/leakage.json) found no
remaining shared IDs or normalized texts. This does not rule out paraphrases.
The vectorizers fit only on training text. An exploratory test score for a
hand-picked setting was seen before the [development sweep](runs/tfidf_sweep.json).
The winning setting used C=1 without class weights. Tuning thresholds increased
cleaned TF-IDF macro-F1 from 0.284 to 0.463.

The earlier [CPU BiLSTM](runs/bilstm/metrics.json) scored 0.437 on those same
5,379 comments. The Kaggle BiLSTM was trained separately. Its 0.442 result is
used in all paired comparisons here. For context, [Demszky et al., Table 4](https://aclanthology.org/2020.acl-main.372.pdf)
report 0.46 macro-F1 for BERT on the original benchmark. Their protocol differs.

## RQ2. Do models confuse nearby emotions?

**Yes, with a weaker association for RoBERTa than for people.** Valence measures
pleasantness and arousal measures activation. For each pair of emotion words,
we compared their distance in this two-dimensional space with how often one
label replaced the other. The calculation excludes neutral and symmetrizes
the two directions of confusion. For example, the model often substituted
curiosity for confusion or annoyance for anger.

| Comparison across 351 emotion pairs | Spearman ρ |
|---|---:|
| Human disagreement vs distance | −0.411 |
| Held-out rater disagreement vs distance | −0.416 |
| Full RoBERTa confusion vs distance | −0.344 |
| Full RoBERTa confusion vs human disagreement | +0.645 |

Each directional Mantel test gave p ≈ 0.0001 with 10,000 permutations of whole
emotion identities. At a fixed 0.5 threshold the model correlation with distance
was −0.253. The direction persisted, but the magnitude depended on thresholding.
Shared wording and category definitions could also explain some of the pattern.

![Confusion and distance for the full model](results/figures/rq2_model_confusion_vs_distance.png)

## RQ3. Can a linear probe recover valence and arousal?

**Pretraining helped. The evidence for extra structure beyond label predictions
is limited.** A ridge regression learned from 3,792 development comments and was
scored on 3,785 test comments. Targets average the human labels’ coordinates,
excluding neutral. The table uses the final first-token vector and reports held-out R².

| Probe input | Valence | Arousal |
|---|---:|---:|
| Random RoBERTa | 0.137 | 0.084 |
| Pretrained RoBERTa | 0.383 | 0.198 |
| Emotion-tuned RoBERTa | 0.688 | 0.535 |
| Emotion-tuned model’s 28 probabilities | 0.676 | 0.535 |

The trained representation added little over the probabilities, especially for
arousal. The targets come directly from the same labels the model learned to
predict. This limits any claim that it independently discovered a psychological
map. [Layer curves](results/figures/rq3_layerwise_valence.png) and
[mean-pooling results](results/rq3_layers_finetuned_mean.csv) provide further checks.

In a separate [PCA of the 27 class means](results/figures/rq3_pca_finetuned.png),
the first component aligned with valence (|r| = 0.891, p ≈ 0.0001). Its
association with arousal was inconclusive (|r| = 0.253, p = 0.203). Component
signs are arbitrary, so these tests use absolute correlations.

## RQ4. Does the classifier preserve mixed emotions?

**It picked up common pairings but assigned too many labels.** With neutral
included, people assigned multiple labels to 15.5% of comments and full RoBERTa
did so for 40.6%. The model exactly matched 168 of 834 multi-label examples.

Excluding neutral, the rates were 12.3% and 17.7%. Rankings of association
strength (normalized pointwise mutual information) correlated at ρ = 0.893
across the 31 emotion pairs seen at least five times in both annotations and
predictions. Exact matches covered only 136 of 664 mixed-emotion comments.
The predicted collapse to a single emotion was unsupported under tuned thresholds.

![Human and model label counts](results/figures/rq4_cardinality.png)

## RQ5. Did emotion training help on thinking traps?

**The predicted low-data benefit was inconclusive.** The 24 runs compared
vanilla and emotion-tuned RoBERTa with the same subsets, fresh classification
heads and three matched seeds. The split contained 487 training, 105 development
and 105 test prompts across 14 categories.

| Training share | Examples | Vanilla F1 | Emotion-tuned F1 | Paired difference ± SD |
|---|---:|---:|---:|---:|
| 10% | 49 | 0.237 | 0.239 | +0.003 ± 0.078 |
| 25% | 122 | 0.377 | 0.336 | −0.041 ± 0.012 |
| 50% | 244 | 0.429 | 0.417 | −0.012 ± 0.042 |
| 100% | 487 | 0.490 | 0.451 | −0.039 ± 0.042 |

Differences are computed before rounding. At 10%, the differences ranged from
−0.087 to +0.051. At 25%, all three favored vanilla. Three seeds on one small
test split cannot establish a general transfer penalty. A supplementary
[frozen BiLSTM comparison](results/figures/frozen_transfer.png) also showed
no consistent advantage.

![Transfer learning curves](results/figures/rq5_learning_curves.png)

## Try the model

[Open Circumplex on Hugging Face](https://huggingface.co/spaces/Kufio/circumplex).
Choose **Mixed** and click **Analyze text** to see all 28 scores, their
development thresholds and the illustrative valence–arousal map. The first
analysis downloads a 125.2 MB model plus 16.4 MB for the tokenizer and runtime.
Inference runs in your browser. Avoid private text. This demo is for research
and teaching only and cannot assess anyone's mental health.

The browser runs an INT8 ONNX export of the fully fine-tuned RoBERTa model (seed 42).
On the same 5,379 cleaned test comments with unchanged per-label thresholds,
the browser scored **0.516 macro-F1** and PyTorch scored **0.519**.
These are single-seed scores. See the [browser benchmark](browser_demo/benchmark.json)
and [local build instructions](browser_demo/README.md).

For the local Gradio demo, run `python demo/app.py` after installing the demo dependencies and restoring
trusted model files under `runs/`. For the full trained model, see the
[private bundle instructions](results/README.md#demo). Token highlights use
Integrated Gradients. The affect map is illustrative. Avoid entering private text.

## What I learned

> _Placeholder for the author to write after the GPU runs._

## How it works (short version)

```
GoEmotions TSV/HF ──► data.py ──► tokenizer/vocab ──► DataLoader (dynamic padding)
                                                   │
               ┌───────────────────────────────────┴───────────────────────────┐
               ▼                                                               ▼
     models/bilstm.py (from scratch)                       models/transformer.py (RoBERTa + own head, opt. LoRA)
               └───────────────────────────────┬───────────────────────────────┘
                                               ▼
                           train.py: one loop for both (AMP, grad accumulation, clipping,
                           warmup + linear decay, early stopping on dev macro-F1, best checkpoint)
                                               ▼
                           evaluate.py: per-class thresholds, F1, ECE, bootstrap, permutation tests
                                               ▼
                 analysis/: confusion (RQ2), probing (RQ3), co-occurrence (RQ4), attribution
                           transfer.py (RQ5)       demo/app.py (Gradio)
```

See **[LEARNING.md](LEARNING.md)** for a file-by-file walkthrough with worked numbers.

## Reproduce

```bash
make install       # pinned deps + package (Python 3.11+)
make test          # unit and integration tests
make smoke         # every training path on CPU, about 1 minute
make baseline      # TF-IDF + LR, real numbers, about 1 minute on CPU
make vad           # builds data/emotion_vad.csv from the official NRC VAD lexicon
make analysis      # local runs only. See results/README.md for the Kaggle study
```

### Kaggle training and restart

Import [train_kaggle.ipynb](notebooks/train_kaggle.ipynb) into a private notebook.
Enable Internet and a CUDA GPU. For the reported study, paste `03e153c421be44d4a22749f6072749b94dbba5aa`
into `REVISION`. Budget roughly 3 to 5 hours on a T4, including the three seeds,
four ablations, probes, transfer and packaging. This is a planning estimate
based on the individual stage budgets. Hardware, downloads and early stopping
can change it substantially.

- For one pass, leave `TRAIN_ONLY = False` and `RESTORE = None`. Save a version
  with Run All. For a durable break, run with `TRAIN_ONLY = True` first and
  verify that the saved output contains `runs/revision.txt` and model files.
- In a fresh notebook, attach the saved private output. Set `RESTORE = Path("...")`
  to the mounted directory containing `runs/`, or both final ZIPs. Use the same
  commit, set `TRAIN_ONLY = False` and run all cells. Existing local runs take
  precedence. Saved neural epochs, finished fits, transfer rows and individual
  embedding files are reused. An interrupted epoch or transfer fit repeats.
  Files lost before any output was saved cannot be recovered.
- Keep both `circumplex_results.zip` and `circumplex_checkpoints.zip` private.
  Extract results into a separate workspace for analysis. The results include
  embeddings for all three encoders. Rebuild the local VAD table with `make vad`.

Each neural classification run writes `runs/<name>/` with the resolved `config.yaml` (plus git commit,
torch/CUDA versions, GPU name), `metrics.json`, `curve.csv`, `predictions.npz` and
`errors.jsonl` (the 50 most confident false positives). Python, NumPy and torch
(CPU + CUDA) are all seeded.

## Data and licences

| Resource | Source | Licence | Notes |
|---|---|---|---|
| GoEmotions (simplified splits) | [Google Research](https://github.com/google-research/google-research/tree/master/goemotions/data) | Apache-2.0 | 43,410 / 5,426 / 5,427 before cleaning. Downloaded at runtime. |
| GoEmotions rater-level data | storage.googleapis.com/gresearch/goemotions | same release | Only `id`, `rater_id`, label columns used. Author/subreddit columns dropped on load |
| Ekman + sentiment mappings | `ekman_mapping.json`, `sentiment_mapping.json` from the release | Apache-2.0 | vendored unchanged in `data/goemotions/` |
| NRC VAD Lexicon (Aug 2018, Mohammad) | [Lexicon and terms of use](https://saifmohammad.com/WebPages/nrc-vad.html) | Non-commercial research and education. No redistribution. Contact the author for commercial licensing. | Downloaded locally. Both the lexicon and derived 27-row table are excluded from Git and the ZIPs. |
| Thinking traps (Sharma et al., 2023) | [Cognitive Reframing](https://github.com/behavioral-data/Cognitive-Reframing) | [CC BY-NC-ND 4.0](https://github.com/behavioral-data/Cognitive-Reframing/blob/main/LICENSE.md) | Research only. Downloaded at runtime and excluded from Git and the ZIPs. |

The Shreevastava & Foltz (2021) Kaggle distortion dataset was the other candidate. It
could not be inspected from the build environment (Kaggle was unreachable), and the
Sharma et al. data was directly downloadable with a clear licence, so that is what RQ5
uses.

## Limitations

- **Label quality.** In the raw release (checked here: 211,225 ratings of 58,011
  comments by 82 raters), most comments have 3 raters and about 31% have 5. The
  official splits keep labels that at least 2 raters agreed on (per the release
  README). The [original paper](https://aclanthology.org/2020.acl-main.372.pdf)
  describes the rater population. A consensus label is an annotation decision,
  not a direct measurement of the writer's state.
- **Ceiling effects.** With noisy labels, "model vs label" agreement is capped. A
  model can be "wrong" where raters also disagree.
- **Reddit English only.** Comments are short and informal, with names and religions
  masked (`[NAME]`, `[RELIGION]`). Reddit's user base is not representative (it is commonly
  reported to skew young, male and US-based), so none of this generalises to other populations, languages or clinical text.
- **VA coordinates for labels, not texts.** Each emotion *word* gets one lexicon
  coordinate. The RQ3 probe target is the average of an example's label coordinates,
  a proxy rather than a rating of the text itself.
- **RQ3 is partly circular** for the fine-tuned model: the target is a function of the
  labels the model was trained on. That's why the pretrained-only, random-init and
  "probe the 28 outputs" controls exist (see LEARNING.md).
- **Human confusion uses the same raters as the consensus.** A rater's own vote
  counts toward the gold labels they are compared against, which biases human
  confusion downward. The pattern across pairs, not the absolute level, is what's
  compared.
- **RQ5 is small.** The 105 test examples cover 14 classes. Some small training
  subsets lack positive examples of individual labels.

## Ethics

- Not a diagnostic or clinical tool. The model card lists out-of-scope uses.
- No user profiling. Author and subreddit metadata are dropped when loading. Nothing
  aggregates predictions per person.
- The thinking-traps data is used only for research, under its NC-ND licence, and
  is not redistributed.

## Citations

- Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., & Ravi, S. (2020). *GoEmotions: A Dataset of Fine-Grained Emotions.* ACL 2020. arXiv:2005.00547.
- Mohammad, S. M. (2018). *Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words.* ACL 2018.
- Russell, J. A. (1980). *A circumplex model of affect.* Journal of Personality and Social Psychology, 39(6), 1161–1178.
- Sharma, A., Rushton, K., Lin, I. W., Wadden, D., Lucas, K. G., Miner, A. S., Nguyen, T., & Althoff, T. (2023). *Cognitive Reframing of Negative Thoughts through Human-Language Model Interaction.* ACL 2023.
- Liu, Y. et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv:1907.11692.
- Hu, E. J. et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685.
- Sundararajan, M., Taly, A., & Yan, Q. (2017). *Axiomatic Attribution for Deep Networks.* ICML 2017.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal Loss for Dense Object Detection.* ICCV 2017.
- Mantel, N. (1967). *The detection of disease clustering and a generalized regression approach.* Cancer Research, 27(2), 209–220.

## Licence

Code: MIT (see [LICENSE](LICENSE)). The datasets and lexicon keep their own
licences, listed under [Data and licences](#data-and-licences); none of them is
redistributed here.
