"""
ReviewGuard AI — Flask Application Entry Point

Fixes applied:
  #10 — Error handling: try/except around every model load with clear messages
  #12 — Prediction logging: SQLite DB stores every prediction
  #13 — Batch prediction: POST /predict/batch accepts list of reviews
  #14 — Dynamic confusion matrix: /metrics endpoint reads model_comparison.csv
"""

import os
import re
import sys
import csv
import json
import pickle
import logging
import sqlite3
from datetime import datetime

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.corpus import wordnet
from flask import Flask, request, jsonify, render_template

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger(__name__)

# ── NLTK data ─────────────────────────────────────────────────────────────────
for pkg in ('punkt_tab', 'stopwords', 'wordnet', 'averaged_perceptron_tagger_eng', 'omw-1.4'):
    nltk.download(pkg, quiet=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
DATA_DIR    = os.path.join(BASE_DIR, 'data')
SRC_DIR     = os.path.join(BASE_DIR, 'src')
DB_PATH     = os.path.join(BASE_DIR, 'data', 'predictions.db')
sys.path.insert(0, SRC_DIR)

# ── Input validation constants ────────────────────────────────────────────────
MIN_WORDS = 10
MIN_CHARS = 50
MAX_BATCH = 50   # max reviews per batch request

# ── Issue #10: Safe model loader with clear error messages ────────────────────
def _load_pkl(filename: str):
    """Load a pickle file with a clear FileNotFoundError message."""
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: '{path}'. "
            f"Run 'python src/ml_models.py' to train and save models."
        )
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed to load '{path}': {e}") from e

# Load TF-IDF vectorizer
try:
    vectorizer = _load_pkl('tfidf_vectorizer.pkl')
    log.info("TF-IDF vectorizer loaded.")
except (FileNotFoundError, RuntimeError) as e:
    log.error(str(e))
    raise SystemExit(1) from e

# Load classical ML models
ML_MODELS = {}
for _name, _file in [
    ('logistic_regression', 'logistic_regression_model.pkl'),
    ('naive_bayes',         'naive_bayes_model.pkl'),
    ('svm',                 'svm_model.pkl'),
    ('random_forest',       'random_forest_model.pkl'),
]:
    try:
        ML_MODELS[_name] = _load_pkl(_file)
        log.info(f"Loaded: {_name}")
    except (FileNotFoundError, RuntimeError) as e:
        log.error(str(e))
        raise SystemExit(1) from e

MODEL_LABELS = {
    'logistic_regression': 'Logistic Regression',
    'naive_bayes':         'Naive Bayes',
    'svm':                 'SVM',
    'random_forest':       'Random Forest',
    'bert':                'BERT (Deep Learning)',
}

# Load BERT (optional)
bert_predictor = None
BERT_MODEL_DIR = os.path.join(MODELS_DIR, 'bert_model')
try:
    from bert_model import load_bert_for_inference
    bert_predictor = load_bert_for_inference(BERT_MODEL_DIR)
    log.info("BERT model loaded.")
except FileNotFoundError:
    log.warning("BERT not trained yet. Run 'python src/bert_model.py' to train.")
except Exception as e:
    log.warning(f"Could not load BERT: {e}")

# ── Text preprocessing (lemmatization — Issue #6) ─────────────────────────────
_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words('english'))

def _get_wordnet_pos(tag: str) -> str:
    if tag.startswith('J'): return wordnet.ADJ
    if tag.startswith('V'): return wordnet.VERB
    if tag.startswith('N'): return wordnet.NOUN
    if tag.startswith('R'): return wordnet.ADV
    return wordnet.NOUN

def preprocess(text: str) -> str:
    """Clean → tokenise → remove stopwords → lemmatize (POS-aware)."""
    text   = str(text).lower()
    text   = re.sub(r'[^a-zA-Z\s]', '', text)
    text   = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in _stop_words and len(t) > 1]
    tagged = pos_tag(tokens)
    lemmas = [_lemmatizer.lemmatize(t, _get_wordnet_pos(p)) for t, p in tagged]
    return ' '.join(lemmas)

# ── Input validation ──────────────────────────────────────────────────────────
def validate_review(text: str):
    """Returns (is_valid, error_message|None)."""
    text = text.strip()
    if not text:
        return False, 'Review text is empty.'
    if len(text) < MIN_CHARS:
        return False, (
            f'Review too short ({len(text)} chars). '
            f'Minimum {MIN_CHARS} characters required.'
        )
    if len(text.split()) < MIN_WORDS:
        return False, (
            f'Review too short ({len(text.split())} words). '
            f'Minimum {MIN_WORDS} words required.'
        )
    return True, None

# ── Issue #12: SQLite prediction logger ───────────────────────────────────────
def _init_db():
    """Create predictions table if it doesn't exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp  TEXT    NOT NULL,
            review     TEXT    NOT NULL,
            model      TEXT    NOT NULL,
            prediction INTEGER NOT NULL,
            label      TEXT    NOT NULL,
            confidence REAL    NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def _log_prediction(review: str, model: str, prediction: int,
                    label: str, confidence: float):
    """Insert one prediction row into SQLite."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            'INSERT INTO predictions (timestamp,review,model,prediction,label,confidence) '
            'VALUES (?,?,?,?,?,?)',
            (datetime.utcnow().isoformat(), review[:500], model,
             prediction, label, confidence)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        log.warning(f"Could not log prediction: {e}")

def _get_recent_predictions(limit: int = 20) -> list:
    """Fetch the most recent predictions from SQLite."""
    try:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            'SELECT timestamp, review, model, label, confidence '
            'FROM predictions ORDER BY id DESC LIMIT ?', (limit,)
        ).fetchall()
        conn.close()
        return [
            {'timestamp': r[0], 'review': r[1], 'model': r[2],
             'label': r[3], 'confidence': r[4]}
            for r in rows
        ]
    except Exception:
        return []

def _get_prediction_stats() -> dict:
    """Aggregate stats from the predictions log."""
    try:
        conn = sqlite3.connect(DB_PATH)
        total = conn.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]
        fake  = conn.execute("SELECT COUNT(*) FROM predictions WHERE label='fake'").fetchone()[0]
        genuine = total - fake
        conn.close()
        return {'total': total, 'fake': fake, 'genuine': genuine}
    except Exception:
        return {'total': 0, 'fake': 0, 'genuine': 0}

# ── Issue #14: Dynamic metrics from CSV ───────────────────────────────────────
def _load_model_metrics() -> list:
    """Read model_comparison.csv and return as list of dicts."""
    path = os.path.join(DATA_DIR, 'model_comparison.csv')
    if not os.path.exists(path):
        return []
    try:
        import pandas as pd
        df = pd.read_csv(path)
        return df.to_dict(orient='records')
    except Exception as e:
        log.warning(f"Could not load model_comparison.csv: {e}")
        return []

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
_init_db()

# ── Single prediction helper ──────────────────────────────────────────────────
def _run_prediction(review_text: str, model_key: str) -> dict:
    """Run inference and return result dict. Raises ValueError on bad input."""
    is_valid, err = validate_review(review_text)
    if not is_valid:
        raise ValueError(err)
    if model_key not in MODEL_LABELS:
        raise ValueError(f'Unknown model: {model_key}')

    if model_key == 'bert':
        if bert_predictor is None:
            raise RuntimeError(
                'BERT not trained. Run python src/bert_model.py first.'
            )
        r = bert_predictor.predict(review_text)
        return {
            'prediction':   r['prediction'],
            'label':        r['label'],
            'confidence':   r['confidence'],
            'prob_genuine': r['prob_genuine'],
            'prob_fake':    r['prob_fake'],
            'model_used':   'bert',
            'model_label':  MODEL_LABELS['bert'],
        }

    processed  = preprocess(review_text)
    features   = vectorizer.transform([processed])
    model      = ML_MODELS[model_key]
    prediction = int(model.predict(features)[0])
    proba      = model.predict_proba(features)[0].tolist()
    return {
        'prediction':   prediction,
        'label':        'fake' if prediction == 1 else 'genuine',
        'confidence':   round(max(proba) * 100, 1),
        'prob_genuine': round(proba[0] * 100, 1),
        'prob_fake':    round(proba[1] * 100, 1),
        'model_used':   model_key,
        'model_label':  MODEL_LABELS[model_key],
    }

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template(
        'index.html',
        bert_available = bert_predictor is not None,
    )

@app.route('/predict', methods=['POST'])
def predict():
    """Single review prediction."""
    data        = request.get_json(force=True)
    review_text = data.get('review', '').strip()
    model_key   = data.get('model', 'logistic_regression')

    try:
        result = _run_prediction(review_text, model_key)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 503

    # Issue #12: log to SQLite
    _log_prediction(
        review_text, model_key,
        result['prediction'], result['label'], result['confidence']
    )
    return jsonify(result)

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Issue #13 — Batch prediction.

    Accepts JSON: { "reviews": ["text1", "text2", ...], "model": "logistic_regression" }
    Returns:      { "results": [ {...}, {...} ], "total": N, "fake": N, "genuine": N }
    """
    data      = request.get_json(force=True)
    reviews   = data.get('reviews', [])
    model_key = data.get('model', 'logistic_regression')

    if not isinstance(reviews, list) or len(reviews) == 0:
        return jsonify({'error': 'Provide a non-empty "reviews" list.'}), 400
    if len(reviews) > MAX_BATCH:
        return jsonify({'error': f'Maximum {MAX_BATCH} reviews per batch.'}), 400

    results = []
    for i, review in enumerate(reviews):
        try:
            r = _run_prediction(str(review), model_key)
            r['index'] = i
            _log_prediction(str(review), model_key,
                            r['prediction'], r['label'], r['confidence'])
        except (ValueError, RuntimeError) as e:
            r = {'index': i, 'error': str(e)}
        results.append(r)

    fake    = sum(1 for r in results if r.get('label') == 'fake')
    genuine = sum(1 for r in results if r.get('label') == 'genuine')
    return jsonify({
        'results': results,
        'total':   len(results),
        'fake':    fake,
        'genuine': genuine,
    })

@app.route('/metrics')
def metrics():
    """
    Issue #14 — Dynamic model metrics from model_comparison.csv.
    Used by the Analytics page to avoid hardcoded numbers.
    """
    return jsonify({
        'models':      _load_model_metrics(),
        'predictions': _get_prediction_stats(),
    })

@app.route('/history')
def history():
    """Return recent prediction history from SQLite."""
    limit = min(int(request.args.get('limit', 20)), 100)
    return jsonify(_get_recent_predictions(limit))

@app.route('/status')
def status():
    """Health-check endpoint."""
    return jsonify({
        'ml_models':      list(ML_MODELS.keys()),
        'bert_available': bert_predictor is not None,
        'min_words':      MIN_WORDS,
        'min_chars':      MIN_CHARS,
        'max_batch':      MAX_BATCH,
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
