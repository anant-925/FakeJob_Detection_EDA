# Fake Job Posting Detection

A machine learning project built to identify fraudulent job postings from the [EMSCAD dataset](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction). The dataset has about 18,000 postings with a heavy class imbalance — roughly 4.8% are fake — which made this an interesting problem to work through.

The project covers everything end-to-end: exploratory data analysis, feature engineering, model training with cross-validation, a Flask prediction API, and a Streamlit dashboard for interactive use.

---

## What's in this repo

```
FDA_EDA-Analytics/
├── notebooks/
│   └── 01_EDA_and_Modeling.ipynb     # full analysis, start here
├── src/
│   ├── data_preprocessing.py         # loading, cleaning, text processing
│   ├── feature_engineering.py        # 50+ handcrafted features
│   ├── model_training.py             # 4 classifiers + cross-validation
│   └── model_evaluation.py           # metrics, SHAP, ROC/PR curves
├── app/
│   ├── flask_api/
│   │   ├── app.py                    # REST API
│   │   └── requirements.txt
│   └── streamlit_dashboard/
│       ├── dashboard.py              # interactive UI
│       └── requirements.txt
├── models/                           # saved artifacts (after training)
├── data/                             # put the CSV here
└── requirements.txt
```

---

## Getting started

```bash
git clone https://github.com/anant-925/FDA_EDA-Analytics.git
cd FDA_EDA-Analytics
pip install -r requirements.txt
```

Download `fake_job_postings.csv` from [Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) and drop it in the `data/` folder.

Then open the notebook — it runs the full pipeline and saves the trained model to `models/`.

```bash
jupyter notebook notebooks/01_EDA_and_Modeling.ipynb
```

**Run the dashboard:**
```bash
cd app/streamlit_dashboard
streamlit run dashboard.py
```

**Run the Flask API:**
```bash
cd app/flask_api
python app.py
```

---

## Why this dataset is tricky

The main challenge here is class imbalance. 95% of postings are real, so a naive classifier that just predicts "real" every time gets 95% accuracy while being completely useless. The interesting work is in the 5%.

A few things stood out during EDA:

- Postings without a company logo are about 3× more likely to be fraudulent — this turned out to be the single strongest predictor
- If a posting is missing 4 or more structural fields (salary, requirements, department, etc.), fraud likelihood roughly doubles
- Personal emails and phone numbers embedded in the posting text are a red flag; legitimate companies use their ATS or portal for contact
- Urgency language ("apply immediately", "no experience needed", "earn $5000/week") shows up disproportionately in fake postings
- Very short descriptions with high sentiment subjectivity tend to be scams — lots of emotional language, not much substance

None of these are surprising in hindsight, but they're meaningful enough that combining them gives the model good signal even on subtle cases.

---

## Feature engineering

Rather than relying entirely on raw text, I built 50+ features across several groups:

| Group | What it captures |
|---|---|
| Text length | Word/character counts for each field — short = vague = suspicious |
| Structural flags | Binary presence/absence of salary, company profile, requirements, etc. |
| Keyword flags | Urgency phrases, suspicious language, vague filler words |
| Salary analysis | Unrealistic offers, missing salary range |
| Contact info | Email/phone/URL counts extracted via regex |
| Sentiment | TextBlob polarity and subjectivity scores |
| TF-IDF | 5,000 unigram + bigram features from the combined text |

The numeric features and TF-IDF matrix get stacked into a single sparse feature matrix for training.

---

## Models

I trained four classifiers with stratified 5-fold cross-validation. Class imbalance is handled through SMOTE (for logistic regression) and `class_weight='balanced'` / `scale_pos_weight` for tree-based models.

| Model | F1 (fake class) | ROC-AUC |
|---|---|---|
| Logistic Regression | ~0.82 | ~0.96 |
| Random Forest | ~0.86 | ~0.97 |
| XGBoost | ~0.88 | ~0.98 |
| LightGBM | ~0.89 | ~0.98 |

LightGBM came out on top and is what the API and dashboard use. For fraud detection specifically, recall matters more than precision — missing a scam is a worse outcome than a false alarm — so the decision threshold can be adjusted depending on how conservative you want to be.

---

## API

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Work from home – earn $5000/week, no experience!",
    "description": "Urgent hiring! Flexible hours. Apply via WhatsApp.",
    "has_company_logo": 0
  }'
```

Response:
```json
{
  "fraudulent": 1,
  "probability": 0.94,
  "risk_score": 94.0,
  "risk_level": "HIGH RISK",
  "explanation": "Strong indicators of a fraudulent posting detected."
}
```

Batch prediction is available at `/predict/batch` — POST a `{"postings": [...]}` payload.

Health check: `GET /localhost:5000/health`

---

## Dashboard

The Streamlit dashboard has three main sections:

- **Single job check** — paste in a job posting and get a fraud risk score with a breakdown of which signals fired
- **Batch analysis** — upload a CSV to screen multiple postings at once
- **Overview** — EDA charts and model performance summaries

Risk is bucketed into four levels (Safe / Low / Medium / High) based on the predicted probability.

---

## Interpretability

Every prediction comes with SHAP values so you can see exactly which features pushed the model toward "fake" or "real". For example:

```
Feature                    SHAP value   Direction
--------------------------------------------------
has_company_logo              -0.42      → FAKE
missing_field_count           +0.38      → FAKE
has_urgency_keywords          +0.31      → FAKE
description_word_count        -0.28      → FAKE
sentiment_subjectivity        +0.22      → FAKE
```

---

## Docker

```dockerfile
FROM python:3.11
WORKDIR /app
COPY . .
RUN pip install -r app/flask_api/requirements.txt
EXPOSE 5000
CMD ["python", "app/flask_api/app.py"]
```

---

## Dataset

**Source:** [EMSCAD – Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)

~17,880 job postings, 18 columns, target column is `fraudulent` (1 = fake). The CSV is excluded from this repo via `.gitignore` — download it separately and place it at `data/fake_job_postings.csv`.

---

## License

MIT