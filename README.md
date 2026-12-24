# CyberShield Tanglish


**Live demo:** https://cybershield-ai12.streamlit.app/
CyberShield Tanglish is an explainable AI safety dashboard for detecting toxic language in Tamil-English (Tanglish) comments. It combines a hand-curated lexicon engine with TF-IDF machine-learning category models, then shows *why* a comment was flagged instead of returning only a toxic/clean label.

## What it does

- Detects toxic Tanglish comments and classifies them into five categories:
  - Insult
  - Threat
  - Hate speech
  - Body shaming
  - Harassment
- Shows matched lexicon terms and phrases as evidence
- Explains category-model predictions with influential words
- Distinguishes identity mention from identity attack
- Includes prediction, explainability, evaluation, and human-review pages
- Treats the system as a detection and explanation aid, not an automatic punishment system

## Screenshots

![CyberShield home](docs/screenshots/home.png)

![Toxic result](docs/screenshots/toxic-result.png)

![Explainability](docs/screenshots/explainability.png)

![Evaluation dashboard](docs/screenshots/evaluation.png)

![Human review queue](docs/screenshots/review-queue.png)

## Tech stack

- Python
- Streamlit
- scikit-learn
- TF-IDF features
- Pandas and Plotly
- Hand-curated Tanglish lexicons

## How it works

1. The lexicon engine checks the comment for toxic terms, phrases, spelling variants, and category patterns.
2. If the comment passes the toxic gate, TF-IDF category models predict which toxicity categories apply.
3. The explainability layer shows matched terms and influential model words.
4. Low-reliability categories are clearly marked for human review.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate the virtual environment with `.venv\Scripts\activate`.

## Project structure

```txt
.
├── app.py                    # Streamlit entry point
├── prediction_page.py        # Toxicity prediction UI
├── explainability_page.py    # Evidence and explanation UI
├── evaluation_page.py        # Evaluation dashboard
├── review_page.py            # Human review workflow
├── core/                     # Inference and supporting modules
├── lexicons/                 # Hand-curated Tanglish lexicons
├── models/                   # Trained category models and metrics
├── evaluation/               # Evaluation outputs
├── tests/                    # Tests
├── POLICY_REFERENCE.md       # Category definitions and safety stance
├── DATASET_FACTS.md          # Dataset summary
└── PERFORMANCE_GUIDELINES.md # Reliability and performance notes
```

## Data and limitations

- The main labelled dataset is hand-built and currently small (241 rows).
- Body-shaming and harassment have very few positive examples, so those category classifiers are provisional and should not be trusted without human review.
- Tanglish spelling variation, sarcasm, and context remain difficult cases.
- A separate public Kaggle Tanglish dataset was inspected but not merged into training because its single binary label cannot honestly produce the five category labels used here.

See [POLICY_REFERENCE.md](POLICY_REFERENCE.md), [DATASET_FACTS.md](DATASET_FACTS.md), and [PERFORMANCE_GUIDELINES.md](PERFORMANCE_GUIDELINES.md) for details.

## Future work

- Collect and label more Tanglish examples, especially for rare categories
- Add screenshots and a short demo video
- Deploy a public demo
- Improve context and sarcasm handling
- Select and add a license
