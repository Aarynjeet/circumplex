# Circumplex

- Built a PyTorch classifier for 28 emotion labels and raised test macro-F1 from 0.463 with TF-IDF to 0.527 with LoRA across three seeds.
- Fine-tuned RoBERTa with 316,444 trainable parameters instead of 124 million and checked the performance gap with paired bootstrap tests on 5,379 comments.
- Compared model errors with human disagreements across 351 emotion pairs and found a 0.645 rank correlation using a 10,000-permutation test.
