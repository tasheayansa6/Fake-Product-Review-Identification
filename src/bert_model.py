"""
bert_model.py — BERT fine-tuning for fake review detection.

Usage (training):
    python src/bert_model.py

The trained model is saved to models/bert_model/ and can be loaded
by app.py for inference via the /predict endpoint.
"""

import os
import sys
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
_SRC_DIR    = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR   = os.path.join(_SRC_DIR, '..')
DATA_PATH   = os.path.join(_ROOT_DIR, 'data', 'deceptive-opinion.csv')
BERT_SAVE   = os.path.join(_ROOT_DIR, 'models', 'bert_model')

# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ══════════════════════════════════════════════════════════════════════════════
class ReviewDataset(Dataset):
    """PyTorch Dataset — tokenises raw review text for BERT."""

    def __init__(self, texts, labels, tokenizer, max_len: int = 256):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            add_special_tokens  = True,
            max_length          = self.max_len,
            padding             = 'max_length',
            truncation          = True,
            return_attention_mask = True,
            return_tensors      = 'pt',
        )
        return {
            'input_ids':      encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels':         torch.tensor(int(self.labels[idx]), dtype=torch.long),
        }


# ══════════════════════════════════════════════════════════════════════════════
class BERTTrainer:
    """Fine-tunes bert-base-uncased for binary fake-review classification."""

    def __init__(
        self,
        model_name: str = 'bert-base-uncased',
        max_len:    int = 256,
        batch_size: int = 8,
        epochs:     int = 3,
        lr:         float = 2e-5,
    ):
        self.model_name = model_name
        self.max_len    = max_len
        self.batch_size = batch_size
        self.epochs     = epochs
        self.lr         = lr
        self.device     = device
        self.model      = None
        self.tokenizer  = BertTokenizer.from_pretrained(model_name)
        print(f"Device: {device}")

    # ── Data loaders ──────────────────────────────────────────────────────────
    def _make_loaders(self, X_train, X_test, y_train, y_test):
        def _vals(x):
            return x.values if hasattr(x, 'values') else x

        train_ds = ReviewDataset(_vals(X_train), _vals(y_train),
                                 self.tokenizer, self.max_len)
        test_ds  = ReviewDataset(_vals(X_test),  _vals(y_test),
                                 self.tokenizer, self.max_len)
        return (
            DataLoader(train_ds, batch_size=self.batch_size, shuffle=True,
                       num_workers=0, pin_memory=False),
            DataLoader(test_ds,  batch_size=self.batch_size, shuffle=False,
                       num_workers=0, pin_memory=False),
        )

    # ── Single epoch ──────────────────────────────────────────────────────────
    def _train_epoch(self, loader, optimizer) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in tqdm(loader, desc='  train', leave=False):
            ids   = batch['input_ids'].to(self.device)
            mask  = batch['attention_mask'].to(self.device)
            lbls  = batch['labels'].to(self.device)
            optimizer.zero_grad()
            out   = self.model(input_ids=ids, attention_mask=mask, labels=lbls)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            total_loss += out.loss.item()
        return total_loss / len(loader)

    # ── Evaluation ────────────────────────────────────────────────────────────
    def _evaluate(self, loader) -> dict:
        self.model.eval()
        preds, actuals = [], []
        with torch.no_grad():
            for batch in tqdm(loader, desc='  eval ', leave=False):
                ids  = batch['input_ids'].to(self.device)
                mask = batch['attention_mask'].to(self.device)
                out  = self.model(input_ids=ids, attention_mask=mask)
                preds.extend(torch.argmax(out.logits, dim=1).cpu().numpy())
                actuals.extend(batch['labels'].numpy())
        return {
            'accuracy':  round(accuracy_score(actuals, preds),  4),
            'precision': round(precision_score(actuals, preds), 4),
            'recall':    round(recall_score(actuals, preds),    4),
            'f1_score':  round(f1_score(actuals, preds),        4),
            'confusion_matrix': confusion_matrix(actuals, preds),
            'report': classification_report(actuals, preds,
                                            target_names=['Genuine', 'Fake']),
        }

    # ── Full training loop ────────────────────────────────────────────────────
    def train(self, X_train, X_test, y_train, y_test) -> dict:
        print(f"\nInitialising BERT ({self.model_name}) …")
        self.model = BertForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2
        ).to(self.device)

        train_loader, test_loader = self._make_loaders(
            X_train, X_test, y_train, y_test
        )
        optimizer = AdamW(self.model.parameters(), lr=self.lr)

        print(f"Training for {self.epochs} epoch(s) …")
        for epoch in range(1, self.epochs + 1):
            loss    = self._train_epoch(train_loader, optimizer)
            metrics = self._evaluate(test_loader)
            print(
                f"  Epoch {epoch}/{self.epochs} — "
                f"loss={loss:.4f}  acc={metrics['accuracy']:.4f}  "
                f"f1={metrics['f1_score']:.4f}"
            )

        print("\nFinal evaluation:")
        final = self._evaluate(test_loader)
        print(final['report'])
        return final

    # ── Save / load ───────────────────────────────────────────────────────────
    def save(self, path: str = BERT_SAVE):
        if self.model is None:
            raise RuntimeError("No model to save — call train() first.")
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"BERT model saved → {path}")

    def load(self, path: str = BERT_SAVE):
        self.model     = BertForSequenceClassification.from_pretrained(path).to(self.device)
        self.tokenizer = BertTokenizer.from_pretrained(path)
        self.model.eval()
        print(f"BERT model loaded ← {path}")

    # ── Single-text inference ─────────────────────────────────────────────────
    def predict(self, text: str) -> dict:
        """
        Returns:
            prediction  : 0 = genuine, 1 = fake
            label       : 'genuine' | 'fake'
            confidence  : probability of predicted class (0–1)
            prob_genuine: probability of class 0
            prob_fake   : probability of class 1
        """
        if self.model is None:
            raise RuntimeError("Model not loaded — call load() first.")
        enc = self.tokenizer(
            text,
            add_special_tokens   = True,
            max_length           = self.max_len,
            padding              = 'max_length',
            truncation           = True,
            return_attention_mask= True,
            return_tensors       = 'pt',
        )
        with torch.no_grad():
            out   = self.model(
                input_ids      = enc['input_ids'].to(self.device),
                attention_mask = enc['attention_mask'].to(self.device),
            )
            probs = torch.softmax(out.logits, dim=1)[0].cpu().tolist()
            pred  = int(torch.argmax(out.logits, dim=1).item())

        return {
            'prediction':   pred,
            'label':        'fake' if pred == 1 else 'genuine',
            'confidence':   round(max(probs) * 100, 1),
            'prob_genuine': round(probs[0] * 100, 1),
            'prob_fake':    round(probs[1] * 100, 1),
        }

    @property
    def is_loaded(self) -> bool:
        return self.model is not None


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers for app.py
# ══════════════════════════════════════════════════════════════════════════════
def load_bert_for_inference(path: str = BERT_SAVE) -> 'BERTTrainer':
    """
    Convenience function used by app.py.
    Returns a ready-to-use BERTTrainer with the model loaded.
    Raises FileNotFoundError if the model hasn't been trained yet.
    """
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"BERT model not found at '{path}'. "
            "Run  python src/bert_model.py  to train it first."
        )
    trainer = BERTTrainer()
    trainer.load(path)
    return trainer


# ══════════════════════════════════════════════════════════════════════════════
#  Entry point — train and save
# ══════════════════════════════════════════════════════════════════════════════
def _load_data():
    df = pd.read_csv(DATA_PATH)
    X  = df['text'].values
    y  = df['deceptive'].map({'truthful': 0, 'deceptive': 1}).values
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


if __name__ == '__main__':
    X_train, X_test, y_train, y_test = _load_data()

    trainer = BERTTrainer(max_len=256, batch_size=8, epochs=3)
    metrics = trainer.train(X_train, X_test, y_train, y_test)
    trainer.save()

    print("\nBERT training complete.")
    print(f"  Accuracy  : {metrics['accuracy']}")
    print(f"  Precision : {metrics['precision']}")
    print(f"  Recall    : {metrics['recall']}")
    print(f"  F1-Score  : {metrics['f1_score']}")
