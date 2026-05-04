import sys, os
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import pickle

# Download NLTK resources
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

class TextPreprocessor:
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text):
        """Clean and normalize text"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove special characters, numbers, and extra whitespace
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_and_remove_stopwords(self, text):
        """Tokenize text and remove stopwords"""
        tokens = word_tokenize(text)
        tokens = [token for token in tokens if token not in self.stop_words]
        return tokens
    
    def stem_tokens(self, tokens):
        """Apply stemming to tokens"""
        return [self.stemmer.stem(token) for token in tokens]
    
    def preprocess_text(self, text):
        """Complete preprocessing pipeline"""
        # Clean text
        cleaned = self.clean_text(text)
        
        # Tokenize and remove stopwords
        tokens = self.tokenize_and_remove_stopwords(cleaned)
        
        # Apply stemming
        stemmed_tokens = self.stem_tokens(tokens)
        
        # Join back to string
        return ' '.join(stemmed_tokens)

def load_and_preprocess_data():
    """Load and preprocess the dataset"""
    print("Loading dataset...")
    _src_dir  = os.path.dirname(os.path.abspath(__file__))
    _data_dir = os.path.join(_src_dir, '..', 'data')
    df = pd.read_csv(os.path.join(_data_dir, 'deceptive-opinion.csv'))
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor()
    
    # Preprocess text
    print("Preprocessing text...")
    df['processed_text'] = df['text'].apply(preprocessor.preprocess_text)
    
    # Convert labels to binary
    df['label'] = df['deceptive'].map({'truthful': 0, 'deceptive': 1})
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'], 
        df['label'], 
        test_size=0.2, 
        random_state=42,
        stratify=df['label']
    )
    
    # Create TF-IDF features
    print("Creating TF-IDF features...")
    tfidf_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf = tfidf_vectorizer.transform(X_test)
    
    # Save vectorizer
    _models_dir = os.path.join(_src_dir, '..', 'models')
    os.makedirs(_models_dir, exist_ok=True)
    with open(os.path.join(_models_dir, 'tfidf_vectorizer.pkl'), 'wb') as f:
        pickle.dump(tfidf_vectorizer, f)
    
    # Save processed data
    processed_df = df[['processed_text', 'label', 'deceptive', 'hotel', 'polarity', 'source']]
    processed_df.to_csv(os.path.join(_data_dir, 'processed_dataset.csv'), index=False)
    
    print(f"Training set size: {X_train_tfidf.shape}")
    print(f"Test set size: {X_test_tfidf.shape}")
    print(f"Label distribution - Train: {y_train.value_counts().to_dict()}")
    print(f"Label distribution - Test: {y_test.value_counts().to_dict()}")
    
    return X_train_tfidf, X_test_tfidf, y_train, y_test, tfidf_vectorizer

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, vectorizer = load_and_preprocess_data()
    print("Data preprocessing completed successfully!")
