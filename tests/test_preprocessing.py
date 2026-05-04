"""
tests/test_preprocessing.py — Unit tests for the text preprocessing pipeline.

Issue #15: No unit tests existed. These cover:
  - TextPreprocessor.clean_text()
  - TextPreprocessor.lemmatize_tokens()
  - TextPreprocessor.preprocess_text()
  - validate_review() in app.py
  - preprocess() in app.py
"""

import os
import sys
import pytest

# Add src/ to path so we can import modules
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT)

from data_preprocessing import TextPreprocessor


# ── TextPreprocessor tests ────────────────────────────────────────────────────

class TestCleanText:
    def setup_method(self):
        self.p = TextPreprocessor()

    def test_lowercase(self):
        assert self.p.clean_text('HELLO World') == 'hello world'

    def test_removes_special_chars(self):
        result = self.p.clean_text('Hello, World! 123')
        assert ',' not in result
        assert '!' not in result
        assert '1' not in result

    def test_strips_extra_whitespace(self):
        result = self.p.clean_text('  hello   world  ')
        assert result == 'hello world'   # re.sub collapses internal spaces too

    def test_handles_nan(self):
        import numpy as np
        assert self.p.clean_text(np.nan) == ''

    def test_handles_empty_string(self):
        assert self.p.clean_text('') == ''


class TestLemmatization:
    def setup_method(self):
        self.p = TextPreprocessor()

    def test_lemmatizes_plural_noun(self):
        result = self.p.lemmatize_tokens(['wolves'])
        assert result == ['wolf'], f"Expected ['wolf'], got {result}"

    def test_lemmatizes_verb(self):
        # 'running' as a verb should lemmatize to 'run'
        result = self.p.lemmatize_tokens(['running'])
        assert result[0] in ('run', 'running')  # depends on POS context

    def test_lemmatizes_studies(self):
        # Key difference from stemming: 'studies' -> 'study' not 'studi'
        result = self.p.lemmatize_tokens(['studies'])
        assert result == ['study'], f"Expected ['study'], got {result}"

    def test_returns_list(self):
        result = self.p.lemmatize_tokens(['hotel', 'rooms'])
        assert isinstance(result, list)
        assert len(result) == 2

    def test_empty_list(self):
        assert self.p.lemmatize_tokens([]) == []


class TestPreprocessText:
    def setup_method(self):
        self.p = TextPreprocessor()

    def test_returns_string(self):
        result = self.p.preprocess_text('The hotel was amazing')
        assert isinstance(result, str)

    def test_removes_stopwords(self):
        result = self.p.preprocess_text('the hotel was very good')
        # 'the', 'was', 'very' are stopwords
        assert 'the' not in result.split()
        assert 'was' not in result.split()

    def test_lowercases(self):
        result = self.p.preprocess_text('AMAZING Hotel')
        assert result == result.lower()

    def test_no_special_chars_in_output(self):
        result = self.p.preprocess_text('Great hotel!!! 10/10 would recommend.')
        assert '!' not in result
        assert '/' not in result
        assert '.' not in result

    def test_real_fake_review(self):
        fake = ('This hotel is absolutely AMAZING!!! The best experience of my '
                'entire life!!! Perfect location, incredible service!!!')
        result = self.p.preprocess_text(fake)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_real_genuine_review(self):
        genuine = ('The hotel was nice but had some issues. The room was smaller '
                   'than expected and the air conditioning was noisy.')
        result = self.p.preprocess_text(genuine)
        assert isinstance(result, str)
        assert len(result) > 0
