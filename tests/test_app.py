"""
tests/test_app.py — Unit tests for the Flask app endpoints.

Issue #15: Tests for:
  - validate_review()
  - preprocess()
  - GET /
  - POST /predict (valid + invalid inputs)
  - POST /predict/batch
  - GET /status
  - GET /metrics
  - GET /history
"""

import os
import sys
import json
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'src'))

import app as flask_app


@pytest.fixture
def client():
    flask_app.app.config['TESTING'] = True
    with flask_app.app.test_client() as c:
        yield c


# ── validate_review ───────────────────────────────────────────────────────────

class TestValidateReview:
    def test_empty_string(self):
        valid, msg = flask_app.validate_review('')
        assert not valid
        assert 'empty' in msg.lower()

    def test_too_short_chars(self):
        valid, msg = flask_app.validate_review('good hotel')
        assert not valid
        assert 'short' in msg.lower()

    def test_too_few_words(self):
        # 9 words, each 6 chars — passes char check but fails word check
        text = 'great hotel room service staff location clean comfortable'
        valid, msg = flask_app.validate_review(text)
        assert not valid
        assert 'short' in msg.lower()

    def test_valid_review(self):
        text = ('The hotel was nice overall but had a few issues worth mentioning. '
                'The location is excellent and the staff were friendly.')
        valid, msg = flask_app.validate_review(text)
        assert valid
        assert msg is None

    def test_minimum_boundary(self):
        # Exactly MIN_WORDS words, each long enough
        words = ['excellent'] * flask_app.MIN_WORDS
        text  = ' '.join(words)
        valid, _ = flask_app.validate_review(text)
        assert valid


# ── preprocess ────────────────────────────────────────────────────────────────

class TestPreprocess:
    def test_returns_string(self):
        result = flask_app.preprocess('The hotel was amazing')
        assert isinstance(result, str)

    def test_lowercases(self):
        result = flask_app.preprocess('AMAZING HOTEL')
        assert result == result.lower()

    def test_removes_stopwords(self):
        result = flask_app.preprocess('the hotel was very good')
        assert 'the' not in result.split()

    def test_non_empty_for_valid_input(self):
        result = flask_app.preprocess('great hotel room service staff')
        assert len(result) > 0


# ── Flask endpoints ───────────────────────────────────────────────────────────

class TestIndexRoute:
    def test_returns_200(self, client):
        r = client.get('/')
        assert r.status_code == 200

    def test_returns_html(self, client):
        r = client.get('/')
        assert b'ReviewGuard' in r.data or b'html' in r.data.lower()


class TestPredictRoute:
    VALID_REVIEW = (
        'The hotel was nice overall but had a few issues worth mentioning. '
        'The location is excellent and the staff were very friendly and helpful.'
    )

    def test_valid_request_returns_200(self, client):
        r = client.post('/predict',
                        data=json.dumps({'review': self.VALID_REVIEW,
                                         'model': 'logistic_regression'}),
                        content_type='application/json')
        assert r.status_code == 200

    def test_response_has_required_fields(self, client):
        r = client.post('/predict',
                        data=json.dumps({'review': self.VALID_REVIEW,
                                         'model': 'logistic_regression'}),
                        content_type='application/json')
        data = json.loads(r.data)
        for field in ('prediction', 'label', 'confidence', 'prob_genuine', 'prob_fake'):
            assert field in data, f"Missing field: {field}"

    def test_label_is_fake_or_genuine(self, client):
        r = client.post('/predict',
                        data=json.dumps({'review': self.VALID_REVIEW,
                                         'model': 'logistic_regression'}),
                        content_type='application/json')
        data = json.loads(r.data)
        assert data['label'] in ('fake', 'genuine')

    def test_confidence_between_0_and_100(self, client):
        r = client.post('/predict',
                        data=json.dumps({'review': self.VALID_REVIEW,
                                         'model': 'logistic_regression'}),
                        content_type='application/json')
        data = json.loads(r.data)
        assert 0 <= data['confidence'] <= 100

    def test_probabilities_sum_to_100(self, client):
        r = client.post('/predict',
                        data=json.dumps({'review': self.VALID_REVIEW,
                                         'model': 'logistic_regression'}),
                        content_type='application/json')
        data = json.loads(r.data)
        total = data['prob_genuine'] + data['prob_fake']
        assert abs(total - 100.0) < 0.5   # allow small rounding

    def test_empty_review_returns_400(self, client):
        r = client.post('/predict',
                        data=json.dumps({'review': '', 'model': 'logistic_regression'}),
                        content_type='application/json')
        assert r.status_code == 400

    def test_short_review_returns_400(self, client):
        r = client.post('/predict',
                        data=json.dumps({'review': 'good hotel',
                                         'model': 'logistic_regression'}),
                        content_type='application/json')
        assert r.status_code == 400

    def test_unknown_model_returns_400(self, client):
        r = client.post('/predict',
                        data=json.dumps({'review': self.VALID_REVIEW,
                                         'model': 'nonexistent_model'}),
                        content_type='application/json')
        assert r.status_code == 400

    def test_all_four_models(self, client):
        for model in ('logistic_regression', 'naive_bayes', 'svm', 'random_forest'):
            r = client.post('/predict',
                            data=json.dumps({'review': self.VALID_REVIEW,
                                             'model': model}),
                            content_type='application/json')
            assert r.status_code == 200, f"Model {model} failed"


class TestBatchPredictRoute:
    REVIEWS = [
        'The hotel was nice overall but had a few issues worth mentioning. Location excellent.',
        'This hotel is absolutely AMAZING!!! Best experience of my entire life!!! Perfect!!!',
        'Decent stay for the price. Room was clean but small. Staff were helpful enough.',
    ]

    def test_valid_batch_returns_200(self, client):
        r = client.post('/predict/batch',
                        data=json.dumps({'reviews': self.REVIEWS,
                                         'model': 'logistic_regression'}),
                        content_type='application/json')
        assert r.status_code == 200

    def test_response_has_results_list(self, client):
        r = client.post('/predict/batch',
                        data=json.dumps({'reviews': self.REVIEWS,
                                         'model': 'logistic_regression'}),
                        content_type='application/json')
        data = json.loads(r.data)
        assert 'results' in data
        assert len(data['results']) == len(self.REVIEWS)

    def test_response_has_summary_counts(self, client):
        r = client.post('/predict/batch',
                        data=json.dumps({'reviews': self.REVIEWS,
                                         'model': 'logistic_regression'}),
                        content_type='application/json')
        data = json.loads(r.data)
        assert 'total' in data
        assert 'fake' in data
        assert 'genuine' in data
        assert data['fake'] + data['genuine'] == data['total']

    def test_empty_list_returns_400(self, client):
        r = client.post('/predict/batch',
                        data=json.dumps({'reviews': [], 'model': 'logistic_regression'}),
                        content_type='application/json')
        assert r.status_code == 400

    def test_short_reviews_get_error_field(self, client):
        r = client.post('/predict/batch',
                        data=json.dumps({'reviews': ['too short'],
                                         'model': 'logistic_regression'}),
                        content_type='application/json')
        data = json.loads(r.data)
        assert 'error' in data['results'][0]


class TestStatusRoute:
    def test_returns_200(self, client):
        r = client.get('/status')
        assert r.status_code == 200

    def test_has_ml_models(self, client):
        data = json.loads(client.get('/status').data)
        assert 'ml_models' in data
        assert len(data['ml_models']) == 4

    def test_has_bert_available_flag(self, client):
        data = json.loads(client.get('/status').data)
        assert 'bert_available' in data
        assert isinstance(data['bert_available'], bool)


class TestMetricsRoute:
    def test_returns_200(self, client):
        r = client.get('/metrics')
        assert r.status_code == 200

    def test_has_models_key(self, client):
        data = json.loads(client.get('/metrics').data)
        assert 'models' in data

    def test_has_predictions_key(self, client):
        data = json.loads(client.get('/metrics').data)
        assert 'predictions' in data


class TestHistoryRoute:
    def test_returns_200(self, client):
        r = client.get('/history')
        assert r.status_code == 200

    def test_returns_list(self, client):
        data = json.loads(client.get('/history').data)
        assert isinstance(data, list)
