"""
analyze_dataset.py — Exploratory Data Analysis (EDA) for the
Deceptive Opinion Spam Corpus.

Fixes (Issue #9):
  - Proper module structure with functions (not a bare script)
  - Correct relative path to data/deceptive-opinion.csv
  - Full EDA visualisations:
      * Class distribution pie chart
      * Review length distribution (words + chars)
      * Top 20 unigrams per class (bar chart)
      * Word clouds for fake vs genuine reviews
      * Hotel and polarity breakdown
      * Source distribution
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter

warnings.filterwarnings('ignore')

# ── Paths ─────────────────────────────────────────────────────────────────────
_SRC_DIR  = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.join(_SRC_DIR, '..')
_DATA_DIR = os.path.join(_ROOT_DIR, 'data')
_IMG_DIR  = os.path.join(_ROOT_DIR, 'static', 'images')

DATA_PATH = os.path.join(_DATA_DIR, 'deceptive-opinion.csv')


# ══════════════════════════════════════════════════════════════════════════════
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the dataset and add derived columns."""
    df = pd.read_csv(path)
    df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))
    df['char_count'] = df['text'].apply(lambda x: len(str(x)))
    df['label']      = df['deceptive'].map({'truthful': 0, 'deceptive': 1})
    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print basic dataset statistics."""
    print('=' * 55)
    print('  DATASET SUMMARY')
    print('=' * 55)
    print(f'  Shape          : {df.shape}')
    print(f'  Columns        : {list(df.columns)}')
    print(f'  Missing values : {df.isnull().sum().sum()}')
    print()
    print('  Class distribution:')
    print(df['deceptive'].value_counts().to_string(header=False))
    print()
    print('  Hotel distribution:')
    print(df['hotel'].value_counts().to_string(header=False))
    print()
    print('  Polarity distribution:')
    print(df['polarity'].value_counts().to_string(header=False))
    print()
    print('  Source distribution:')
    print(df['source'].value_counts().to_string(header=False))
    print()
    print('  Review length (words):')
    print(df.groupby('deceptive')['word_count'].describe().round(1).to_string())
    print()
    print('  Sample TRUTHFUL review:')
    print(' ', df[df['deceptive'] == 'truthful']['text'].iloc[0][:200], '...')
    print()
    print('  Sample DECEPTIVE review:')
    print(' ', df[df['deceptive'] == 'deceptive']['text'].iloc[0][:200], '...')


# ── Plot helpers ──────────────────────────────────────────────────────────────
def _save(fig, name: str) -> None:
    os.makedirs(_IMG_DIR, exist_ok=True)
    path = os.path.join(_IMG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f'  Saved -> {path}')


def plot_class_distribution(df: pd.DataFrame) -> None:
    """Pie + bar chart of class balance."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    counts = df['deceptive'].value_counts()
    axes[0].pie(counts, labels=['Truthful', 'Deceptive'],
                colors=['#10b981', '#ef4444'], autopct='%1.1f%%',
                startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2))
    axes[0].set_title('Class Distribution', fontsize=13, fontweight='bold')

    axes[1].bar(['Truthful', 'Deceptive'], counts.values,
                color=['#10b981', '#ef4444'], edgecolor='white', linewidth=1.5)
    for i, v in enumerate(counts.values):
        axes[1].text(i, v + 5, str(v), ha='center', fontweight='bold')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Review Count by Class', fontsize=13, fontweight='bold')
    axes[1].set_ylim(0, max(counts.values) * 1.15)
    axes[1].grid(axis='y', alpha=0.3)

    plt.suptitle('Dataset Class Balance', fontsize=14, y=1.02)
    plt.tight_layout()
    _save(fig, 'eda_class_distribution.png')
    plt.show()


def plot_review_length_distribution(df: pd.DataFrame) -> None:
    """Overlapping histograms of word count and char count by class."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    fake    = df[df['deceptive'] == 'deceptive']
    genuine = df[df['deceptive'] == 'truthful']

    for ax, col, xlabel in [
        (axes[0], 'word_count', 'Word Count'),
        (axes[1], 'char_count', 'Character Count'),
    ]:
        ax.hist(genuine[col], bins=30, alpha=0.65, color='#10b981',
                label='Genuine', edgecolor='white')
        ax.hist(fake[col],    bins=30, alpha=0.65, color='#ef4444',
                label='Fake',    edgecolor='white')
        ax.axvline(genuine[col].mean(), color='#059669', linestyle='--',
                   linewidth=1.5, label=f'Genuine mean={genuine[col].mean():.0f}')
        ax.axvline(fake[col].mean(),    color='#dc2626', linestyle='--',
                   linewidth=1.5, label=f'Fake mean={fake[col].mean():.0f}')
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'{xlabel} Distribution', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.suptitle('Review Length: Genuine vs Fake', fontsize=14, y=1.02)
    plt.tight_layout()
    _save(fig, 'eda_length_distribution.png')
    plt.show()


def plot_top_ngrams(df: pd.DataFrame, n: int = 20) -> None:
    """Top-N unigrams for fake vs genuine reviews (side by side)."""
    import re
    from nltk.corpus import stopwords
    import nltk
    nltk.download('stopwords', quiet=True)
    stop = set(stopwords.words('english'))

    def _top_words(texts, n):
        words = []
        for t in texts:
            words.extend([
                w for w in re.sub(r'[^a-z\s]', '', str(t).lower()).split()
                if w not in stop and len(w) > 2
            ])
        return Counter(words).most_common(n)

    fake_top    = _top_words(df[df['deceptive'] == 'deceptive']['text'], n)
    genuine_top = _top_words(df[df['deceptive'] == 'truthful']['text'],  n)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, data, color, title in [
        (axes[0], fake_top,    '#ef4444', f'Top {n} Words — Fake Reviews'),
        (axes[1], genuine_top, '#10b981', f'Top {n} Words — Genuine Reviews'),
    ]:
        words, counts = zip(*data)
        ax.barh(list(reversed(words)), list(reversed(counts)),
                color=color, alpha=0.8, edgecolor='white')
        ax.set_xlabel('Frequency', fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

    plt.suptitle('Most Frequent Words by Class', fontsize=14, y=1.01)
    plt.tight_layout()
    _save(fig, 'eda_top_ngrams.png')
    plt.show()


def plot_hotel_breakdown(df: pd.DataFrame) -> None:
    """Stacked bar chart of fake vs genuine per hotel."""
    pivot = df.groupby(['hotel', 'deceptive']).size().unstack(fill_value=0)
    pivot = pivot.sort_values('deceptive', ascending=False)

    fig, ax = plt.subplots(figsize=(14, 6))
    pivot.plot(kind='bar', ax=ax, color=['#ef4444', '#10b981'],
               edgecolor='white', linewidth=0.8)
    ax.set_xlabel('Hotel', fontsize=11)
    ax.set_ylabel('Number of Reviews', fontsize=11)
    ax.set_title('Fake vs Genuine Reviews per Hotel', fontsize=13, fontweight='bold')
    ax.legend(['Deceptive', 'Truthful'], fontsize=10)
    ax.tick_params(axis='x', rotation=45)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    _save(fig, 'eda_hotel_breakdown.png')
    plt.show()


def plot_wordcloud(df: pd.DataFrame) -> None:
    """Word clouds for fake and genuine reviews."""
    try:
        from wordcloud import WordCloud
    except ImportError:
        print('  wordcloud not installed — skipping word cloud plot.')
        print('  Install with: pip install wordcloud')
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, label, color, title in [
        (axes[0], 'deceptive', 'Reds',   'Fake Reviews — Word Cloud'),
        (axes[1], 'truthful',  'Greens', 'Genuine Reviews — Word Cloud'),
    ]:
        text = ' '.join(df[df['deceptive'] == label]['text'].values)
        wc   = WordCloud(
            width=800, height=400,
            background_color='white',
            colormap=color,
            max_words=150,
            collocations=False,
        ).generate(text)
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(title, fontsize=13, fontweight='bold', pad=12)

    plt.suptitle('Word Clouds: Fake vs Genuine Reviews', fontsize=14, y=1.01)
    plt.tight_layout()
    _save(fig, 'eda_wordclouds.png')
    plt.show()


def run_full_eda(df: pd.DataFrame = None) -> None:
    """Run the complete EDA pipeline."""
    if df is None:
        df = load_data()

    print_summary(df)

    print('\nGenerating EDA plots...')
    plot_class_distribution(df)
    plot_review_length_distribution(df)
    plot_top_ngrams(df)
    plot_hotel_breakdown(df)
    plot_wordcloud(df)

    print('\nEDA complete. All plots saved to static/images/')


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    run_full_eda()
