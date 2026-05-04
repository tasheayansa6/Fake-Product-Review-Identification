# ReviewGuard AI — Fake Product Review Identification

An AI-powered web application that detects deceptive hotel reviews using classical Machine Learning and NLP techniques.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-2.3-black?logo=flask)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Live Demo

> Deployed on Render: [https://fake-product-review-identification.onrender.com](https://fake-product-review-identification.onrender.com)

---

## Features

- **4 trained ML models** — Logistic Regression (89.7%), SVM (89.4%), Naive Bayes (87.8%), Random Forest (84.4%)
- **Real inference** — TF-IDF vectorisation + classifier pipeline (no keyword heuristics)
- **Interactive UI** — Dashboard, Predict, Dataset, Analytics, About sections
- **Dark mode** — persisted in localStorage
- **Model selector** — switch between all 4 models live

---

## Project Structure

```
Fake Product Review Identification/
├── app.py                  # Flask entry point
├── requirements.txt
├── Procfile                # For Render/Heroku deployment
├── README.md
├── .gitignore
├── data/
│   ├── deceptive-opinion.csv
│   ├── processed_dataset.csv
│   └── model_comparison.csv
├── models/
│   ├── logistic_regression_model.pkl
│   ├── naive_bayes_model.pkl
│   ├── svm_model.pkl
│   ├── random_forest_model.pkl
│   └── tfidf_vectorizer.pkl
├── src/
│   ├── data_preprocessing.py
│   ├── ml_models.py
│   ├── bert_model.py
│   └── analyze_dataset.py
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── images/
├── templates/
│   └── index.html
```

---

## Dataset

**Deceptive Opinion Spam Corpus** — 1,600 hotel reviews from 20 Chicago hotels:
- 800 **truthful** reviews (from TripAdvisor)
- 800 **deceptive** reviews (crowdsourced via Amazon Mechanical Turk)

> Ott et al., 2011 — *Finding Deceptive Opinion Spam by Any Stretch of the Imagination*, ACL 2011.

---

## Model Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **Logistic Regression** | **89.69%** | 88.02% | 91.88% | 89.91% |
| SVM | 89.38% | 87.95% | 91.25% | 89.57% |
| Naive Bayes | 87.81% | 84.97% | 91.88% | 88.29% |
| Random Forest | 84.38% | 85.71% | 82.50% | 84.08% |

---

## Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/tasheayansa6/Fake-Product-Review-Identification.git
cd Fake-Product-Review-Identification

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
python app.py

# 4. Open in browser
# http://localhost:5000
```

---

## Tech Stack

- **Backend** — Python 3.11, Flask 2.3
- **ML** — Scikit-learn, NLTK, TF-IDF, Logistic Regression, SVM, Naive Bayes, Random Forest
- **Deep Learning** — PyTorch, HuggingFace Transformers (BERT)
- **Frontend** — Tailwind CSS, Chart.js, Font Awesome
- **Deployment** — Render

---

## Final Year Project — 2026
