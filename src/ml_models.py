import sys, os
import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_preprocessing import load_and_preprocess_data

class MLModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        
    def train_naive_bayes(self, X_train, y_train):
        """Train Naive Bayes model"""
        print("Training Naive Bayes...")
        nb_model = MultinomialNB()
        nb_model.fit(X_train, y_train)
        self.models['naive_bayes'] = nb_model
        return nb_model
    
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression model"""
        print("Training Logistic Regression...")
        lr_model = LogisticRegression(random_state=42, max_iter=1000)
        lr_model.fit(X_train, y_train)
        self.models['logistic_regression'] = lr_model
        return lr_model
    
    def train_svm(self, X_train, y_train):
        """Train SVM model"""
        print("Training SVM...")
        svm_model = SVC(random_state=42, probability=True)
        svm_model.fit(X_train, y_train)
        self.models['svm'] = svm_model
        return svm_model
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        print("Training Random Forest...")
        rf_model = RandomForestClassifier(random_state=42, n_estimators=100)
        rf_model.fit(X_train, y_train)
        self.models['random_forest'] = rf_model
        return rf_model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate a single model"""
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        self.results[model_name] = metrics
        return metrics
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """Train and evaluate all models"""
        # Train all models
        self.train_naive_bayes(X_train, y_train)
        self.train_logistic_regression(X_train, y_train)
        self.train_svm(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        
        # Evaluate all models
        print("\nEvaluating models...")
        for name, model in self.models.items():
            print(f"\nEvaluating {name}...")
            metrics = self.evaluate_model(model, X_test, y_test, name)
            print(f"Accuracy: {metrics['accuracy']:.4f}")
            print(f"Precision: {metrics['precision']:.4f}")
            print(f"Recall: {metrics['recall']:.4f}")
            print(f"F1-Score: {metrics['f1_score']:.4f}")
        
        return self.results
    
    def save_models(self):
        """Save all trained models to models/ directory"""
        _src_dir    = os.path.dirname(os.path.abspath(__file__))
        _models_dir = os.path.join(_src_dir, '..', 'models')
        os.makedirs(_models_dir, exist_ok=True)
        for name, model in self.models.items():
            filepath = os.path.join(_models_dir, f"{name}_model.pkl")
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
            print(f"Saved {filepath}")
    
    def create_comparison_table(self):
        """Create a comparison table of all models"""
        comparison_data = []
        for name, metrics in self.results.items():
            comparison_data.append({
                'Model': name.replace('_', ' ').title(),
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score']
            })
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('Accuracy', ascending=False)
        return df
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices for all models"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        
        for idx, (name, metrics) in enumerate(self.results.items()):
            if idx < 4:  # Plot first 4 models
                sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', 
                           cmap='Blues', ax=axes[idx])
                axes[idx].set_title(f'{name.replace("_", " ").title()}')
                axes[idx].set_xlabel('Predicted')
                axes[idx].set_ylabel('Actual')
        
        plt.tight_layout()
        _images_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'static', 'images')
        os.makedirs(_images_dir, exist_ok=True)
        plt.savefig(os.path.join(_images_dir, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_model_comparison(self):
        """Plot model performance comparison"""
        metrics_df = self.create_comparison_table()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].bar(metrics_df['Model'], metrics_df['Accuracy'])
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Precision
        axes[0, 1].bar(metrics_df['Model'], metrics_df['Precision'])
        axes[0, 1].set_title('Model Precision')
        axes[0, 1].set_ylabel('Precision')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Recall
        axes[1, 0].bar(metrics_df['Model'], metrics_df['Recall'])
        axes[1, 0].set_title('Model Recall')
        axes[1, 0].set_ylabel('Recall')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # F1-Score
        axes[1, 1].bar(metrics_df['Model'], metrics_df['F1-Score'])
        axes[1, 1].set_title('Model F1-Score')
        axes[1, 1].set_ylabel('F1-Score')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        _images_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'static', 'images')
        os.makedirs(_images_dir, exist_ok=True)
        plt.savefig(os.path.join(_images_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
        plt.show()

if __name__ == "__main__":
    # Load preprocessed data
    X_train, X_test, y_train, y_test, vectorizer = load_and_preprocess_data()
    
    # Initialize trainer
    trainer = MLModelTrainer()
    
    # Train and evaluate all models
    results = trainer.train_all_models(X_train, X_test, y_train, y_test)
    
    # Save models
    trainer.save_models()
    
    # Create comparison table
    comparison_df = trainer.create_comparison_table()
    print("\nModel Comparison:")
    print(comparison_df.to_string(index=False))
    
    # Save comparison table
    _data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
    comparison_df.to_csv(os.path.join(_data_dir, 'model_comparison.csv'), index=False)
    
    # Plot results
    trainer.plot_confusion_matrices()
    trainer.plot_model_comparison()
    
    print("\nML model training completed successfully!")
