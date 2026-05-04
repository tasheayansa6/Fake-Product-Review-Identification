"""
data_preprocessing.py — Text cleaning, lemmatization, TF-IDF vectorisation.

Change from stemming to lemmatization (Issue #6):
  - WordNetLemmatizer produces real dictionary words ("studies" -> "study")
  - More accurate than Porter Stemmer ("studies" -> "studi")
  - Standard in NLP research papers
"""

import os
import re
import pickle
import warnings

import nltk
import pandas as pd
import numpy as np
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# Download required NLTK resources
for pkg in ('punkt_tab', 'stopwords', 'wordnet', 'averaged_perceptron_tagger_eng', 'omw-1.4'):
    nltk.download(pkg, quiet=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
_SRC_DIR    = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR   = os.path.join(_SRC_DIR, '..')
_DATA_DIR   = os.path.join(_ROOT_DIR, 'data')
_MODELS_DIR = os.path.join(_ROOT_DIR, 'models')


# ── POS tag helper for lemmatizer ─────────────────────────────────────────────
def _get_wordnet_pos(treebank_tag: str) -> str:
    """Convert Penn Treebank POS tag to WordNet POS tag."""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN   # default


# ══════════════════════════════════════════════════════════════════════════════
class TextPreprocessor:
    """
    Full NLP preprocessing pipeline:
      1. Lowercase
      2. Remove special characters / numbers
      3. Tokenise (NLTK word_tokenize)
      4. Remove stopwords
      5. POS-aware WordNet Lemmatization  ← replaces Porter Stemmer (Issue #6)
    """

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text: str) -> str:
        if pd.isna(text):
            return ''
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def tokenize_and_remove_stopwords(self, text: str) -> list:
        tokens = word_tokenize(text)
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]

    def lemmatize_tokens(self, tokens: list) -> list:
        """POS-aware lemmatization — more accurate than stemming."""
        pos_tags = pos_tag(tokens)
        return [
            self.lemmatizer.lemmatize(token, _get_wordnet_pos(tag))
            for token, tag in pos_tags
        ]

    def preprocess_text(self, text: str) -> str:
        """Full pipeline: clean → tokenise → remove stopwords → lemmatize."""
        cleaned  = self.clean_text(text)
        tokens   = self.tokenize_and_remove_stopwords(cleaned)
        lemmas   = self.lemmatize_tokens(tokens)
        return ' '.join(lemmas)


# ══════════════════════════════════════════════════════════════════════════════
def load_and_preprocess_data(
    data_path: str = None,
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 5000,
    ngram_range: tuple = (1, 2),
):
    """
    Load CSV, preprocess text with lemmatization, build TF-IDF features.

    Returns
    -------
    X_train_tfidf, X_test_tfidf, y_train, y_test, tfidf_vectorizer
    """
    if data_path is None:
        data_path = os.path.join(_DATA_DIR, 'deceptive-opinion.csv')

    print('Loading dataset...')
    df = pd.read_csv(data_path)

    preprocessor = TextPreprocessor()

    print('Preprocessing text (lemmatization)...')
    df['processed_text'] = df['text'].apply(preprocessor.preprocess_text)

    # Binary label: truthful=0, deceptive=1
    df['label'] = df['deceptive'].map({'truthful': 0, 'deceptive': 1})

    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'],
        df['label'],
        test_size=test_size,
        random_state=random_state,
        stratify=df['label'],
    )

    print('Creating TF-IDF features...')
    tfidf_vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
    )
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf  = tfidf_vectorizer.transform(X_test)

    # Persist artefacts
    os.makedirs(_MODELS_DIR, exist_ok=True)
    with open(os.path.join(_MODELS_DIR, 'tfidf_vectorizer.pkl'), 'wb') as f:
        pickle.dump(tfidf_vectorizer, f)

    os.makedirs(_DATA_DIR, exist_ok=True)
    processed_df = df[['processed_text', 'label', 'deceptive', 'hotel', 'polarity', 'source']]
    processed_df.to_csv(os.path.join(_DATA_DIR, 'processed_dataset.csv'), index=False)

    print(f'Training set : {X_train_tfidf.shape}')
    print(f'Test set     : {X_test_tfidf.shape}')
    print(f'Label dist   — Train: {y_train.value_counts().to_dict()}')
    print(f'Label dist   — Test : {y_test.value_counts().to_dict()}')

    return X_train_tfidf, X_test_tfidf, y_train, y_test, tfidf_vectorizer


if __name__ == '__main__':
    X_train, X_test, y_train, y_test, vec = load_and_preprocess_data()
    print('Data preprocessing completed successfully!')

    # Quick lemmatization demo
    p = TextPreprocessor()
    demos = [
        ('studies',  'studi (stem) vs study (lemma)'),
        ('running',  'run (both)'),
        ('better',   'better (stem) vs good (lemma)'),
        ('wolves',   'wolv (stem) vs wolf (lemma)'),
    ]
    print('\nLemmatization vs Stemming comparison:')
    for word, note in demos:
        lemma = p.lemmatize_tokens([word])[0]
        print(f'  {word:12} -> lemma: {lemma:12}  ({note})')
