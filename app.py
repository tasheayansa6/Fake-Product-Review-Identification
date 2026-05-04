"""
ReviewGuard AI — Flask Application Entry Point
"""
import os
import re
import pickle

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from flask import Flask, request, jsonify, render_template

# ── NLTK data ─────────────────────────────────────────────────────────────────
for pkg in ('punkt_tab', 'stopwords', 'wordnet'):
    nltk.download(pkg, quiet=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, 'models')

# ── Load artefacts ────────────────────────────────────────────────────────────
def _load(filename):
    with open(os.path.join(MODELS_DIR, filename), 'rb') as f:
        return pickle.load(f)

vectorizer = _load('tfidf_vectorizer.pkl')

MODELS = {
    'logistic_regression': _load('logistic_regression_model.pkl'),
    'naive_bayes':         _load('naive_bayes_model.pkl'),
    'svm':                 _load('svm_model.pkl'),
    'random_forest':       _load('random_forest_model.pkl'),
}

MODEL_LABELS = {
    'logistic_regression': 'Logistic Regression',
    'naive_bayes':         'Naive Bayes',
    'svm':                 'SVM',
    'random_forest':       'Random Forest',
}

# ── Text preprocessing ────────────────────────────────────────────────────────
_stemmer    = PorterStemmer()
_stop_words = set(stopwords.words('english'))

def preprocess(text: str) -> str:
    text   = str(text).lower()
    text   = re.sub(r'[^a-zA-Z\s]', '', text)
    text   = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    tokens = [_stemmer.stem(t) for t in tokens if t not in _stop_words]
    return ' '.join(tokens)

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data        = request.get_json(force=True)
    review_text = data.get('review', '').strip()
    model_key   = data.get('model', 'logistic_regression')

    if not review_text:
        return jsonify({'error': 'No review text provided'}), 400
    if model_key not in MODELS:
        return jsonify({'error': f'Unknown model: {model_key}'}), 400

    processed  = preprocess(review_text)
    features   = vectorizer.transform([processed])
    model      = MODELS[model_key]
    prediction = int(model.predict(features)[0])
    proba      = model.predict_proba(features)[0].tolist()

    return jsonify({
        'prediction':   prediction,
        'label':        'fake' if prediction == 1 else 'genuine',
        'confidence':   round(max(proba) * 100, 1),
        'prob_genuine': round(proba[0] * 100, 1),
        'prob_fake':    round(proba[1] * 100, 1),
        'model_used':   model_key,
        'model_label':  MODEL_LABELS[model_key],
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
