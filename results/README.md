# Validated Kaggle study

The [training revision](revision.txt) is the version that produced both private
Kaggle archives. This directory contains regenerated summaries. The earlier
CPU runs and figures remain under [runs](../runs/) and [figures](../figures/).

## What was verified

- Both ZIPs passed CRC checks. Their revision markers and all 13 resolved run
  configurations matched the training commit. No expected run was missing.
- All 12 GoEmotions runs passed checks for exact development and test IDs,
  targets, 28 probabilities per row, thresholds refitted on development data,
  best checkpoint selection where applicable, and recomputed metrics including
  1,000-resample intervals. [Split audit](leakage.json)
- All six transformer embedding files and both BiLSTM feature files had the
  expected shapes, finite values, labels and IDs. The local probe cache keys
  differed from Kaggle’s. Independent refits reproduced all 78 pairs of R²
  values exactly. Some ridge fits emitted numerical conditioning warnings.
  The largest observed difference in a selected regularization value was
  1.14 × 10⁻¹³. No archived probe scores were used to select settings.
- [Transfer](transfer.csv) and [frozen features](frozen_transfer.csv) each have
  all 24 combinations. Split counts and aggregate scores were checked.
  These artifacts contain per-run scores, not individual test predictions.
  Independent rescoring of the transfer examples would require rerunning training.
- Both [worked traces](traces.txt) were replayed on CPU with the trained models.
  All 28 probabilities agreed to the displayed precision. The full model and
  BiLSTM also matched spot checks against saved test predictions.
- [Paired comparisons](paired.csv) use A minus B. Each run appears in at least
  one comparison. The full-vs-LoRA pairs share seeds. The remaining comparisons
  use seed 42. The original four tests were reproduced before expanding to 12.
  Interpret p-values as exploratory because several comparisons were made.

## Read the evidence

| Question | Evidence |
|---|---|
| Classification | [Summary](results_table.md), [all labels](per_label.csv), [training frequencies](train_class_counts.csv), [calibration](figures/calibration.png) |
| Confusion | [Raters](figures/rq2_human_confusion.png), [model](figures/rq2_model_confusion.png), [human distances](figures/rq2_human_confusion_vs_distance.png), [model distances](figures/rq2_model_confusion_vs_distance.png) |
| Representations | [Valence](figures/rq3_layerwise_valence.png), [arousal](figures/rq3_layerwise_arousal.png), [fine-tuned PCA](figures/rq3_pca_finetuned.png), [pretrained PCA](figures/rq3_pca_base.png), [random PCA](figures/rq3_pca_random.png) |
| Mixed labels | [Counts](figures/rq4_cardinality.png), [human pairs on train](figures/rq4_human_npmi.png), [model pairs on test](figures/rq4_model_npmi.png) |
| Transfer | [Learning curves](figures/rq5_learning_curves.png), [frozen feature comparison](figures/frozen_transfer.png) |

[Analysis JSON](analysis.json) includes the matched test-set co-occurrence
comparisons, per-model confusion statistics, PCA, probes and paired differences.
The descriptive training heatmap and test prediction heatmap use different
populations. The correlations use matching test rows.

## Reproduce locally

Use the two original trusted private ZIPs from the same notebook revision.
Set the first argument below to their containing folder. Start with an empty
`phase2-private` directory. Run from the repo root after installing the project.
Keep the restored artifacts private. These commands write to a separate directory.

```bash
python -c "from pathlib import Path; from circumplex.kaggle import restore_runs; import sys; restore_runs(Path('phase2-private/runs'), Path('results/revision.txt').read_text().strip(), Path(sys.argv[1]))" "/path/to/private/zips"
python scripts/build_vad.py
python -c "import shutil; shutil.copytree('phase2-private/runs','phase2-private/verified',ignore=shutil.ignore_patterns('analysis','*.pt','*.joblib','tokenizer'))"
python scripts/check_leakage.py --runs phase2-private/verified --out phase2-private/verified/analysis/leakage.json
python scripts/run_analysis.py --runs phase2-private/verified --figures phase2-private/regenerated --main-run roberta_full_s42 --resume-probes
python scripts/validate_kaggle.py phase2-private/runs phase2-private/verified/analysis
```

The first analysis pass refits all probes because the copied directory excludes
the original analysis cache. A restart can use the new local progress files.

## Demo

The reference model is full RoBERTa seed 42. The following command prepares
an isolated inference bundle in a new ignored directory. It exports only the
reference model in safetensors format and excludes both research datasets,
the derived lexicon table, and prediction files.

```bash
python scripts/make_space.py phase2-private/runs/roberta_full_s42 space_out
python space_out/app.py
```

Use the local Gradio installation for CPU testing. For hosting, use a Gradio
Space on [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) with Python
3.12. The hosted app places the model on CUDA at startup and requests a GPU
for each inference. The illustrative map does not require the NRC data.
