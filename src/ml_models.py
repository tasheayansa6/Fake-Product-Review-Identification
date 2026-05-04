"""
ml_models.py — Train, tune, cross-validate and evaluate all ML models.

Pipeline:
  1. Hyperparameter tuning  — GridSearchCV (5-fold CV on train set)
  2. Cross-validation       — 5-fold StratifiedKFold on full dataset
  3. Final evaluation       — held-out test set (80/20 split)
  4. Persist best models    — saved to models/
  5. Visualisations         — confusion matrices, comparison bar chart,
                              CV box-plot, ROC curves, learning curves
"""

import os                          # Issue #11: removed duplicate import
import sys
import warnings
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    learning_curve,          # Issue #7: learning curves
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings('ignore')

# ── Path helpers ──────────────────────────────────────────────────────────────
_SRC_DIR    = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR   = os.path.join(_SRC_DIR, '..')
_MODELS_DIR = os.path.join(_ROOT_DIR, 'models')
_DATA_DIR   = os.path.join(_ROOT_DIR, 'data')
_IMG_DIR    = os.path.join(_ROOT_DIR, 'static', 'images')

sys.path.insert(0, _SRC_DIR)
from data_preprocessing import load_and_preprocess_data   # noqa: E402


# ══════════════════════════════════════════════════════════════════════════════
#  HYPERPARAMETER GRIDS
#  Each entry: (estimator_class, param_grid)
#  GridSearchCV will search these on the training fold only.
# ══════════════════════════════════════════════════════════════════════════════
PARAM_GRIDS = {
    'logistic_regression': (
        LogisticRegression(random_state=42, max_iter=1000),
        {
            'C':       [0.01, 0.1, 1, 10, 100],
            'solver':  ['lbfgs', 'liblinear'],
            'penalty': ['l2'],
        },
    ),
    'naive_bayes': (
        MultinomialNB(),
        {
            'alpha': [0.01, 0.1, 0.5, 1.0, 2.0, 5.0],
        },
    ),
    'svm': (
        SVC(random_state=42, probability=True),
        {
            'C':      [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
            'gamma':  ['scale', 'auto'],
        },
    ),
    'random_forest': (
        RandomForestClassifier(random_state=42),
        {
            'n_estimators':      [100, 200],
            'max_depth':         [None, 10, 20],
            'min_samples_split': [2, 5],
            'max_features':      ['sqrt', 'log2'],
        },
    ),
}


# ══════════════════════════════════════════════════════════════════════════════
class MLModelTrainer:
    """
    Trains, tunes and evaluates all four classifiers.

    Attributes
    ----------
    models   : dict  — best estimator after GridSearchCV
    results  : dict  — held-out test metrics per model
    cv_results: dict — cross-validation scores per model
    tuning_results: dict — best params + CV score from GridSearchCV
    """

    def __init__(self, cv_folds: int = 5):
        self.cv_folds       = cv_folds
        self.models         = {}
        self.results        = {}
        self.cv_results     = {}
        self.tuning_results = {}

    # ── 1. Hyperparameter tuning ──────────────────────────────────────────────
    def tune_model(self, name: str, X_train, y_train) -> object:
        """
        Run GridSearchCV on X_train / y_train.
        Returns the best estimator (already fitted on full X_train).
        """
        estimator, param_grid = PARAM_GRIDS[name]
        inner_cv = StratifiedKFold(n_splits=self.cv_folds,
                                   shuffle=True, random_state=42)

        print(f"\n  [{name}] GridSearchCV — {self.cv_folds}-fold inner CV …")
        gs = GridSearchCV(
            estimator  = estimator,
            param_grid = param_grid,
            cv         = inner_cv,
            scoring    = 'f1',
            n_jobs     = -1,
            verbose    = 0,
            refit      = True,          # refit best params on full X_train
        )
        gs.fit(X_train, y_train)

        self.tuning_results[name] = {
            'best_params':    gs.best_params_,
            'best_cv_f1':     round(gs.best_score_, 4),
        }
        self.models[name] = gs.best_estimator_

        print(f"  [{name}] Best params : {gs.best_params_}")
        print(f"  [{name}] Best CV F1  : {gs.best_score_:.4f}")
        return gs.best_estimator_

    # ── 2. Cross-validation on full dataset ───────────────────────────────────
    def cross_validate_model(self, name: str, X_full, y_full) -> dict:
        """
        Stratified k-fold CV on the *entire* dataset using the best estimator.
        Reports mean ± std for Accuracy, Precision, Recall, F1.
        """
        model    = self.models[name]
        outer_cv = StratifiedKFold(n_splits=self.cv_folds,
                                   shuffle=True, random_state=0)

        print(f"\n  [{name}] {self.cv_folds}-fold cross-validation …")
        cv = cross_validate(
            model, X_full, y_full,
            cv      = outer_cv,
            scoring = {
                'accuracy':  'accuracy',
                'precision': 'precision',
                'recall':    'recall',
                'f1':        'f1',
            },
            n_jobs  = -1,
            return_train_score = False,
        )

        summary = {}
        for metric in ('accuracy', 'precision', 'recall', 'f1'):
            scores = cv[f'test_{metric}']
            summary[metric] = {
                'scores': scores.tolist(),
                'mean':   round(float(scores.mean()), 4),
                'std':    round(float(scores.std()),  4),
            }
            print(f"    {metric:10s}: {scores.mean():.4f} ± {scores.std():.4f}")

        self.cv_results[name] = summary
        return summary

    # ── 3. Final held-out evaluation ──────────────────────────────────────────
    def evaluate_model(self, name: str, X_test, y_test) -> dict:
        """Evaluate the tuned model on the held-out test set."""
        model  = self.models[name]
        y_pred = model.predict(X_test)
        y_prob = (model.predict_proba(X_test)[:, 1]
                  if hasattr(model, 'predict_proba') else None)

        metrics = {
            'accuracy':         round(accuracy_score(y_test, y_pred),  4),
            'precision':        round(precision_score(y_test, y_pred), 4),
            'recall':           round(recall_score(y_test, y_pred),    4),
            'f1_score':         round(f1_score(y_test, y_pred),        4),
            'roc_auc':          round(roc_auc_score(y_test, y_prob), 4)
                                if y_prob is not None else None,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'y_prob':           y_prob,
            'y_pred':           y_pred,
            'y_test':           y_test,
            'classification_report': classification_report(y_test, y_pred,
                                        target_names=['Genuine', 'Fake']),
        }
        self.results[name] = metrics
        return metrics

    # ── 4. Full pipeline ──────────────────────────────────────────────────────
    def train_all_models(self, X_train, X_test, y_train, y_test,
                         X_full=None, y_full=None):
        """
        For every model:
          a) GridSearchCV hyperparameter tuning  (on X_train)
          b) Stratified k-fold cross-validation  (on X_full if provided,
                                                   else X_train)
          c) Final evaluation on held-out X_test

        Parameters
        ----------
        X_full, y_full : optional — full TF-IDF matrix + labels for CV.
                         If None, X_train / y_train are used for CV.
        """
        if X_full is None:
            X_full, y_full = X_train, y_train

        print("=" * 60)
        print("  PHASE 1 — Hyperparameter Tuning (GridSearchCV)")
        print("=" * 60)
        for name in PARAM_GRIDS:
            self.tune_model(name, X_train, y_train)

        print("\n" + "=" * 60)
        print("  PHASE 2 — Cross-Validation (StratifiedKFold)")
        print("=" * 60)
        for name in PARAM_GRIDS:
            self.cross_validate_model(name, X_full, y_full)

        print("\n" + "=" * 60)
        print("  PHASE 3 — Held-Out Test Set Evaluation")
        print("=" * 60)
        for name in PARAM_GRIDS:
            metrics = self.evaluate_model(name, X_test, y_test)
            print(f"\n  [{name}]")
            print(f"    Accuracy  : {metrics['accuracy']:.4f}")
            print(f"    Precision : {metrics['precision']:.4f}")
            print(f"    Recall    : {metrics['recall']:.4f}")
            print(f"    F1-Score  : {metrics['f1_score']:.4f}")
            if metrics['roc_auc']:
                print(f"    ROC-AUC   : {metrics['roc_auc']:.4f}")
            print(f"\n{metrics['classification_report']}")

        return self.results

    # ── 5. Save models ────────────────────────────────────────────────────────
    def save_models(self):
        """Persist all tuned models to models/."""
        os.makedirs(_MODELS_DIR, exist_ok=True)
        for name, model in self.models.items():
            path = os.path.join(_MODELS_DIR, f"{name}_model.pkl")
            with open(path, 'wb') as f:
                pickle.dump(model, f)
            print(f"  Saved → {path}")

    # ── 6. Comparison table ───────────────────────────────────────────────────
    def create_comparison_table(self) -> pd.DataFrame:
        """
        Returns a DataFrame with both held-out test metrics AND
        cross-validation mean F1 for every model.
        """
        rows = []
        for name, m in self.results.items():
            cv_f1 = (self.cv_results[name]['f1']['mean']
                     if name in self.cv_results else None)
            rows.append({
                'Model':        name.replace('_', ' ').title(),
                'Accuracy':     m['accuracy'],
                'Precision':    m['precision'],
                'Recall':       m['recall'],
                'F1-Score':     m['f1_score'],
                'ROC-AUC':      m['roc_auc'],
                'CV F1 (mean)': cv_f1,
                'Best Params':  str(self.tuning_results.get(name, {})
                                    .get('best_params', '')),
            })
        df = pd.DataFrame(rows).sort_values('F1-Score', ascending=False)
        return df

    # ── 7. Plots ──────────────────────────────────────────────────────────────
    def plot_confusion_matrices(self):
        """4-panel confusion matrix heatmap."""
        os.makedirs(_IMG_DIR, exist_ok=True)
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        labels = ['Genuine', 'Fake']

        for idx, (name, metrics) in enumerate(self.results.items()):
            if idx >= 4:
                break
            sns.heatmap(
                metrics['confusion_matrix'],
                annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                ax=axes[idx],
            )
            axes[idx].set_title(
                f"{name.replace('_', ' ').title()}\n"
                f"Acc={metrics['accuracy']:.3f}  F1={metrics['f1_score']:.3f}",
                fontsize=11,
            )
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')

        plt.suptitle('Confusion Matrices — All Models (Tuned)', fontsize=14, y=1.01)
        plt.tight_layout()
        path = os.path.join(_IMG_DIR, 'confusion_matrices.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"  Saved → {path}")

    def plot_model_comparison(self):
        """Grouped bar chart: Accuracy / Precision / Recall / F1 / ROC-AUC."""
        os.makedirs(_IMG_DIR, exist_ok=True)
        df = self.create_comparison_table()

        metrics  = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        x        = np.arange(len(df))
        width    = 0.15
        colors   = ['#667eea', '#764ba2', '#10b981', '#f59e0b', '#ef4444']

        fig, ax = plt.subplots(figsize=(14, 6))
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            vals = df[metric].fillna(0).values
            bars = ax.bar(x + i * width, vals, width, label=metric,
                          color=color, alpha=0.85, edgecolor='white')
            for bar, val in zip(bars, vals):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.003,
                            f'{val:.3f}', ha='center', va='bottom',
                            fontsize=7, rotation=90)

        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(df['Model'], fontsize=11)
        ax.set_ylim(0.75, 1.02)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Comparison — Tuned Models (Held-Out Test Set)',
                     fontsize=13)
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        path = os.path.join(_IMG_DIR, 'model_comparison.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"  Saved → {path}")

    def plot_cv_boxplot(self):
        """
        Box-plot of per-fold F1 scores from cross-validation.
        Shows variance across folds — proves results aren't a lucky split.
        """
        if not self.cv_results:
            print("  No CV results to plot. Run train_all_models() first.")
            return

        os.makedirs(_IMG_DIR, exist_ok=True)
        model_names = list(self.cv_results.keys())
        f1_scores   = [self.cv_results[n]['f1']['scores'] for n in model_names]
        labels      = [n.replace('_', ' ').title() for n in model_names]

        fig, ax = plt.subplots(figsize=(10, 5))
        bp = ax.boxplot(f1_scores, patch_artist=True, notch=False,
                        medianprops=dict(color='white', linewidth=2))

        colors = ['#667eea', '#764ba2', '#10b981', '#f59e0b']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        # Annotate mean
        for i, scores in enumerate(f1_scores, start=1):
            mean = np.mean(scores)
            ax.text(i, mean + 0.003, f'{mean:.4f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylabel('F1-Score (per fold)', fontsize=12)
        ax.set_title(
            f'{self.cv_folds}-Fold Stratified Cross-Validation — F1 Score Distribution',
            fontsize=13,
        )
        ax.set_ylim(0.70, 1.02)
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        path = os.path.join(_IMG_DIR, 'cv_boxplot.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"  Saved → {path}")

    def plot_roc_curves(self):
        """ROC curves for all models on the held-out test set."""
        os.makedirs(_IMG_DIR, exist_ok=True)
        colors = ['#667eea', '#764ba2', '#10b981', '#f59e0b']

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random (AUC = 0.50)')

        for (name, metrics), color in zip(self.results.items(), colors):
            if metrics['y_prob'] is None:
                continue
            fpr, tpr, _ = roc_curve(metrics['y_test'], metrics['y_prob'])
            auc = metrics['roc_auc']
            label = f"{name.replace('_', ' ').title()} (AUC = {auc:.4f})"
            ax.plot(fpr, tpr, color=color, lw=2, label=label)

        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves — All Tuned Models', fontsize=13)
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        path = os.path.join(_IMG_DIR, 'roc_curves.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"  Saved → {path}")

    def plot_learning_curves(self, X_full, y_full, cv: int = 5):
        """
        Issue #7 — Learning curves for all models.

        Shows training score vs cross-validation score as training set size
        grows. Reveals overfitting, underfitting, and whether more data helps.
        """
        os.makedirs(_IMG_DIR, exist_ok=True)
        model_names = list(self.models.keys())
        colors      = ['#667eea', '#764ba2', '#10b981', '#f59e0b']
        train_sizes = np.linspace(0.1, 1.0, 8)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.ravel()

        for idx, (name, color) in enumerate(zip(model_names, colors)):
            model = self.models[name]
            ax    = axes[idx]

            print(f"  [{name}] Computing learning curve …")
            train_sz, train_scores, val_scores = learning_curve(
                model, X_full, y_full,
                train_sizes = train_sizes,
                cv          = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42),
                scoring     = 'f1',
                n_jobs      = -1,
            )

            train_mean = train_scores.mean(axis=1)
            train_std  = train_scores.std(axis=1)
            val_mean   = val_scores.mean(axis=1)
            val_std    = val_scores.std(axis=1)

            ax.plot(train_sz, train_mean, 'o-', color=color,
                    label='Training F1', linewidth=2)
            ax.fill_between(train_sz,
                            train_mean - train_std,
                            train_mean + train_std,
                            alpha=0.15, color=color)

            ax.plot(train_sz, val_mean, 's--', color=color,
                    label='CV F1', linewidth=2, alpha=0.8)
            ax.fill_between(train_sz,
                            val_mean - val_std,
                            val_mean + val_std,
                            alpha=0.10, color=color)

            ax.set_title(name.replace('_', ' ').title(), fontsize=12, fontweight='bold')
            ax.set_xlabel('Training Set Size', fontsize=10)
            ax.set_ylabel('F1-Score', fontsize=10)
            ax.set_ylim(0.60, 1.05)
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)

            # Annotate final gap
            gap = train_mean[-1] - val_mean[-1]
            ax.annotate(
                f'Gap={gap:.3f}',
                xy=(train_sz[-1], val_mean[-1]),
                xytext=(-60, -20), textcoords='offset points',
                fontsize=8, color='gray',
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.8),
            )

        plt.suptitle('Learning Curves — All Tuned Models (F1-Score)',
                     fontsize=14, y=1.01)
        plt.tight_layout()
        path = os.path.join(_IMG_DIR, 'learning_curves.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"  Saved → {path}")

    def print_tuning_summary(self):
        """Print a clean table of best hyperparameters found."""
        print("\n" + "=" * 60)
        print("  HYPERPARAMETER TUNING SUMMARY")
        print("=" * 60)
        for name, info in self.tuning_results.items():
            print(f"\n  {name.replace('_', ' ').title()}")
            print(f"    Best CV F1  : {info['best_cv_f1']}")
            print(f"    Best Params : {info['best_params']}")

    def print_cv_summary(self):
        """Print cross-validation mean ± std for all models."""
        print("\n" + "=" * 60)
        print(f"  {self.cv_folds}-FOLD CROSS-VALIDATION SUMMARY")
        print("=" * 60)
        header = f"  {'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}"
        print(header)
        print("  " + "-" * 62)
        for name, cv in self.cv_results.items():
            row = (
                f"  {name.replace('_', ' ').title():<22}"
                f"  {cv['accuracy']['mean']:.4f}±{cv['accuracy']['std']:.4f}"
                f"  {cv['precision']['mean']:.4f}±{cv['precision']['std']:.4f}"
                f"  {cv['recall']['mean']:.4f}±{cv['recall']['std']:.4f}"
                f"  {cv['f1']['mean']:.4f}±{cv['f1']['std']:.4f}"
            )
            print(row)


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # ── Load data ─────────────────────────────────────────────────────────────
    print("Loading and preprocessing data …")
    X_train, X_test, y_train, y_test, vectorizer = load_and_preprocess_data()

    # Reconstruct full matrix for cross-validation
    from scipy.sparse import vstack
    X_full = vstack([X_train, X_test])
    import numpy as np
    y_full = np.concatenate([y_train.values, y_test.values])

    # ── Train ─────────────────────────────────────────────────────────────────
    trainer = MLModelTrainer(cv_folds=5)
    trainer.train_all_models(
        X_train, X_test, y_train, y_test,
        X_full=X_full, y_full=y_full,
    )

    # ── Summaries ─────────────────────────────────────────────────────────────
    trainer.print_tuning_summary()
    trainer.print_cv_summary()

    # ── Save models ───────────────────────────────────────────────────────────
    print("\nSaving tuned models …")
    trainer.save_models()

    # ── Comparison table ──────────────────────────────────────────────────────
    comparison_df = trainer.create_comparison_table()
    print("\nFinal Model Comparison:")
    print(comparison_df.to_string(index=False))

    os.makedirs(_DATA_DIR, exist_ok=True)
    comparison_df.to_csv(
        os.path.join(_DATA_DIR, 'model_comparison.csv'), index=False
    )
    print(f"\n  Saved → {os.path.join(_DATA_DIR, 'model_comparison.csv')}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nGenerating plots …")
    trainer.plot_confusion_matrices()
    trainer.plot_model_comparison()
    trainer.plot_cv_boxplot()
    trainer.plot_roc_curves()
    trainer.plot_learning_curves(X_full, y_full)   # Issue #7

    print("\n✓ Training pipeline completed successfully.")
