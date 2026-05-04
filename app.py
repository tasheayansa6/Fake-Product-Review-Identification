"""
ReviewGuard AI — Flask Application Entry Point
"""
import os
import re
import sys
import pickle
import logging

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from flask import Flask, request, jsonify, render_template

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger(__name__)

# ── NLTK data ─────────────────────────────────────────────────────────────────
for pkg in ('punkt_tab', 'stopwords', 'wordnet'):
    nltk.download(pkg, quiet=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
SRC_DIR     = os.path.join(BASE_DIR, 'src')
sys.path.insert(0, SRC_DIR)

# ── Input validation constants ────────────────────────────────────────────────
MIN_WORDS   = 10    # minimum words required
MIN_CHARS   = 50    # minimum characters required

# ── Load TF-IDF artefacts ─────────────────────────────────────────────────────
def _load_pkl(filename: str):
    path = os.path.join(MODELS_DIR, filename)
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        log.error(f"Model file not found: {path}")
        raise

vectorizer = _load_pkl('tfidf_vectorizer.pkl')

ML_MODELS = {
    'logistic_regression': _load_pkl('logistic_regression_model.pkl'),
    'naive_bayes':         _load_pkl('naive_bayes_model.pkl'),
    'svm':                 _load_pkl('svm_model.pkl'),
    'random_forest':       _load_pkl('random_forest_model.pkl'),
}

MODEL_LABELS = {
    'logistic_regression': 'Logistic Regression',
    'naive_bayes':         'Naive Bayes',
    'svm':                 'SVM',
    'random_forest':       'Random Forest',
    'bert':                'BERT (Deep Learning)',
}

# ── Load BERT (optional — only if trained model exists) ───────────────────────
bert_predictor = None
BERT_MODEL_DIR = os.path.join(MODELS_DIR, 'bert_model')

try:
    from bert_model import load_bert_for_inference
    bert_predictor = load_bert_for_inference(BERT_MODEL_DIR)
    log.info("BERT model loaded successfully.")
except FileNotFoundError:
    log.warning(
        "BERT model not found. Run 'python src/bert_model.py' to train it. "
        "The /predict endpoint will return an error if 'bert' is selected."
    )
except Exception as e:
    log.warning(f"Could not load BERT model: {e}")

# ── Text preprocessing (mirrors data_preprocessing.py) ───────────────────────
_stemmer    = PorterStemmer()
_stop_words = set(stopwords.words('english'))

def preprocess(text: str) -> str:
    text   = str(text).lower()
    text   = re.sub(r'[^a-zA-Z\s]', '', text)
    text   = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    tokens = [_stemmer.stem(t) for t in tokens if t not in _stop_words]
    return ' '.join(tokens)

def validate_review(text: str):
    """
    Returns (is_valid: bool, error_message: str | None).
    Checks minimum length so short inputs don't get confident predictions.
    """
    text = text.strip()
    if not text:
        return False, 'Review text is empty.'
    if len(text) < MIN_CHARS:
        return False, (
            f'Review is too short ({len(text)} chars). '
            f'Please enter at least {MIN_CHARS} characters for a reliable prediction.'
        )
    word_count = len(text.split())
    if word_count < MIN_WORDS:
        return False, (
            f'Review is too short ({word_count} words). '
            f'Please enter at least {MIN_WORDS} words for a reliable prediction.'
        )
    return True, None

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

@app.route('/')
def index():
    bert_available = bert_predictor is not None
    return render_template('index.html', bert_available=bert_available)

@app.route('/predict', methods=['POST'])
def predict():
    data        = request.get_json(force=True)
    review_text = data.get('review', '').strip()
    model_key   = data.get('model', 'logistic_regression')

    # ── Input validation ──────────────────────────────────────────────────────
    is_valid, err = validate_review(review_text)
    if not is_valid:
        return jsonify({'error': err}), 400

    if model_key not in MODEL_LABELS:
        return jsonify({'error': f'Unknown model: {model_key}'}), 400

    # ── BERT inference ────────────────────────────────────────────────────────
    if model_key == 'bert':
        if bert_predictor is None:
            return jsonify({
                'error': (
                    'BERT model has not been trained yet. '
                    'Run  python src/bert_model.py  to train it.'
                )
            }), 503
        result = bert_predictor.predict(review_text)
        return jsonify({
            'prediction':   result['prediction'],
            'label':        result['label'],
            'confidence':   result['confidence'],
            'prob_genuine': result['prob_genuine'],
            'prob_fake':    result['prob_fake'],
            'model_used':   'bert',
            'model_label':  MODEL_LABELS['bert'],
        })

    # ── TF-IDF + classical ML inference ──────────────────────────────────────
    processed  = preprocess(review_text)
    features   = vectorizer.transform([processed])
    model      = ML_MODELS[model_key]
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

@app.route('/status')
def status():
    """Health-check endpoint — shows which models are loaded."""
    return jsonify({
        'ml_models':      list(ML_MODELS.keys()),
        'bert_available': bert_predictor is not None,
        'min_words':      MIN_WORDS,
        'min_chars':      MIN_CHARS,
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
