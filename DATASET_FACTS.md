# Dataset Facts — CyberShield Tanglish (no speculation, verified only)

- Live model training data: `data/multilabel_dataset.csv`, 241 rows, hand-built.
- Kaggle dataset present in repo: `archive.zip`/`merged.csv`, 990 rows, binary label, **not used to train the deployed model**.
- Kaggle source: "Cyberbullying Dataset Tanglish", uploader mrchamp, https://www.kaggle.com/datasets/mrchamp/cyberbullying-dataset-tanglish — license not yet confirmed.
- Total rows (live dataset): 241. Missing values: 0. Duplicates: 0.
- `is_toxic` positive rows: 120 / 241.
- Category positive counts: insult (largest), threat, hate_speech, body_shaming (10), harassment (8).
- Frozen train/test split: 192 / 49 rows, 0 overlap, split by `comment_text` not index.
- 5 category classifiers (Task 2) use a separate 80/20 split on the 120 toxic rows (24-row test set) via `core/module14_train_category_models.py`.
- One exploratory, non-deployed binary model exists trained on hand-built + Kaggle merged data (`models_kaggle_binary/`) — not referenced anywhere in `core/` or `app.py`.
- Held-out (non-inflated) evaluation numbers: see `evaluation/CONSOLIDATED_EVALUATION.md`.
