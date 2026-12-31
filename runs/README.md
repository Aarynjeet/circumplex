# runs/

Each training run writes `runs/<name>/`:

| File | Contents |
|---|---|
| `config.yaml` | fully resolved config + `_meta` (git commit, torch/CUDA version, GPU) |
| `curve.csv` | one row per evaluation: step, LR, train loss, dev loss, dev macro-F1 (@0.5 and tuned) |
| `metrics.json` | test metrics @0.5 and with dev-tuned thresholds, CIs, per-class, Ekman/sentiment, ECE, params, time |
| `predictions.npz` | dev/test probabilities and labels (for analysis and paired tests) |
| `errors.jsonl` | the 50 most confident test false positives (`failure_category` filled in by hand) |
| `best.pt`, `tokenizer/` or `vocab.txt` | best checkpoint (trainable weights only for LoRA) |

The committed CPU summaries cover TF-IDF, the development sweep, the original
benchmark, and BiLSTM. The saved BiLSTM config's model.name and the corresponding
metrics model_name were corrected from the inherited roberta-base default to bilstm
during the Phase 1 audit. The run used model.type=bilstm. We preserved its original
git metadata, weights, thresholds and scores. The analysis snapshot predates the
BiLSTM run. Regenerate it with make analysis after restoring predictions.
