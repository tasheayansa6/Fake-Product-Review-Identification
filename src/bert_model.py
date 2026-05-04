import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class ReviewDataset(Dataset):
    """Custom dataset for BERT training"""
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class BERTTrainer:
    def __init__(self, model_name='bert-base-uncased', max_len=512, batch_size=16, epochs=3):
        self.model_name = model_name
        self.max_len = max_len
        self.batch_size = batch_size
        self.epochs = epochs
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = None
        self.device = device
        
    def prepare_data(self, X_train, X_test, y_train, y_test):
        """Prepare data loaders for BERT"""
        # Convert to lists if needed
        if hasattr(X_train, 'values'):
            X_train = X_train.values
        if hasattr(X_test, 'values'):
            X_test = X_test.values
        if hasattr(y_train, 'values'):
            y_train = y_train.values
        if hasattr(y_test, 'values'):
            y_test = y_test.values
            
        # Create datasets
        train_dataset = ReviewDataset(X_train, y_train, self.tokenizer, self.max_len)
        test_dataset = ReviewDataset(X_test, y_test, self.tokenizer, self.max_len)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
        
        return train_loader, test_loader
    
    def train_epoch(self, model, data_loader, optimizer):
        """Train for one epoch"""
        model = model.train()
        total_loss = 0
        
        for batch in tqdm(data_loader, desc="Training"):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            optimizer.zero_grad()
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            total_loss += loss.item()
            
            loss.backward()
            optimizer.step()
        
        avg_loss = total_loss / len(data_loader)
        return avg_loss
    
    def evaluate(self, model, data_loader):
        """Evaluate the model"""
        model = model.eval()
        predictions = []
        actual_labels = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                preds = torch.argmax(logits, dim=1)
                
                predictions.extend(preds.cpu().numpy())
                actual_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(actual_labels, predictions)
        precision = precision_score(actual_labels, predictions)
        recall = recall_score(actual_labels, predictions)
        f1 = f1_score(actual_labels, predictions)
        conf_matrix = confusion_matrix(actual_labels, predictions)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': conf_matrix,
            'predictions': predictions,
            'actual_labels': actual_labels
        }
    
    def train(self, X_train, X_test, y_train, y_test):
        """Train BERT model"""
        print("Initializing BERT model...")
        self.model = BertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2  # Binary classification
        )
        self.model.to(self.device)
        
        # Prepare data
        train_loader, test_loader = self.prepare_data(X_train, X_test, y_train, y_test)
        
        # Setup optimizer
        optimizer = AdamW(self.model.parameters(), lr=2e-5)
        
        # Training loop
        print(f"Training BERT for {self.epochs} epochs...")
        train_losses = []
        
        for epoch in range(self.epochs):
            print(f"\nEpoch {epoch + 1}/{self.epochs}")
            
            # Train
            train_loss = self.train_epoch(self.model, train_loader, optimizer)
            train_losses.append(train_loss)
            print(f"Training loss: {train_loss:.4f}")
            
            # Evaluate
            metrics = self.evaluate(self.model, test_loader)
            print(f"Validation - Accuracy: {metrics['accuracy']:.4f}, "
                  f"Precision: {metrics['precision']:.4f}, "
                  f"Recall: {metrics['recall']:.4f}, "
                  f"F1-Score: {metrics['f1_score']:.4f}")
        
        # Final evaluation
        print("\nFinal evaluation...")
        final_metrics = self.evaluate(self.model, test_loader)
        
        return final_metrics, train_losses
    
    def save_model(self, save_path='bert_model'):
        """Save the trained model"""
        if self.model:
            self.model.save_pretrained(save_path)
            self.tokenizer.save_pretrained(save_path)
            print(f"Model saved to {save_path}")
        else:
            print("No model to save")
    
    def load_model(self, load_path='bert_model'):
        """Load a trained model"""
        self.model = BertForSequenceClassification.from_pretrained(load_path)
        self.tokenizer = BertTokenizer.from_pretrained(load_path)
        self.model.to(self.device)
        print(f"Model loaded from {load_path}")
    
    def predict(self, text):
        """Make prediction on a single text"""
        if not self.model:
            print("Model not loaded")
            return None
        
        # Tokenize
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            prediction = torch.argmax(logits, dim=1).item()
            confidence = probs[0][prediction].item()
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'label': 'deceptive' if prediction == 1 else 'truthful'
        }

def load_original_data():
    """Load the original dataset for BERT"""
    df = pd.read_csv('deceptive-opinion.csv')
    
    # Use original text (not preprocessed)
    X = df['text'].values
    y = df['deceptive'].map({'truthful': 0, 'deceptive': 1}).values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Load data
    X_train, X_test, y_train, y_test = load_original_data()
    
    # Initialize trainer
    trainer = BERTTrainer(
        max_len=256,  # Reduced for faster training
        batch_size=8,  # Reduced batch size for memory
        epochs=2  # Reduced epochs for demo
    )
    
    # Train model
    metrics, train_losses = trainer.train(X_train, X_test, y_train, y_test)
    
    # Save model
    trainer.save_model()
    
    # Print results
    print("\nBERT Model Results:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1_score']:.4f}")
    
    # Test with sample reviews
    print("\nTesting with sample reviews...")
    sample_reviews = [
        "This hotel was amazing! The staff was incredibly helpful and the room was spotless. I would definitely stay here again.",
        "I had the worst experience at this hotel. The room was dirty and the staff was rude. Never coming back.",
        "The hotel exceeded all my expectations. Beautiful decor, comfortable beds, and excellent service. Highly recommend!",
        "Terrible customer service. They lost my reservation and made me wait for hours. The room was nothing like the pictures."
    ]
    
    for review in sample_reviews:
        result = trainer.predict(review)
        print(f"\nReview: {review[:50]}...")
        print(f"Prediction: {result['label']} (confidence: {result['confidence']:.4f})")
    
    print("\nBERT training completed successfully!")
