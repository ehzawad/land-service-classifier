#!/usr/bin/env python3
"""
Ultra Quick Classifier Test - Default Parameters First
Test 3 classifiers with default parameters to find the winner quickly
"""

import numpy as np
import pandas as pd
import csv
import json
import os
import pickle
import time
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score, make_scorer

# Top 3 classifier candidates
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier

import warnings
warnings.filterwarnings('ignore')

def load_or_generate_embeddings(filepath: str, cache_file: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load cached embeddings or generate new ones"""

    if os.path.exists(cache_file):
        print(f"📁 Loading cached embeddings from {cache_file}")
        with open(cache_file, 'rb') as f:
            data = pickle.load(f)
        return data['X'], data['y']

    print(f"🔄 Generating embeddings for {filepath}")

    # Load data
    questions, categories = [], []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append(row['question'])
            categories.append(row['category'])

    # Generate embeddings
    model = SentenceTransformer("google/embeddinggemma-300m")
    prompted_texts = [f"task: classification | query: {text}" for text in questions]
    X = model.encode(prompted_texts, show_progress_bar=True,
                     batch_size=32, normalize_embeddings=True)

    # Convert labels
    label2id = {'KHATIYAN': 0, 'LDT': 1, 'LSG': 2, 'MUTATION': 3}
    y = np.array([label2id[cat] for cat in categories])

    # Cache embeddings
    with open(cache_file, 'wb') as f:
        pickle.dump({'X': X, 'y': y}, f)

    print(f"💾 Cached embeddings to {cache_file}")
    return X, y

def test_classifiers():
    """Quick test of 3 classifiers with default parameters"""
    print("⚡ ULTRA QUICK CLASSIFIER TEST")
    print("=" * 50)

    # Load embeddings (cached if available)
    X_train, y_train = load_or_generate_embeddings('gemma_train.csv', 'train_embeddings.pkl')
    X_test, y_test = load_or_generate_embeddings('gemma_test.csv', 'test_embeddings.pkl')

    print(f"📊 Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")
    print(f"📐 Embedding dimension: {X_train.shape[1]}")

    # Create train/validation split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
    )

    # Define classifiers with default parameters
    classifiers = {
        'LogisticRegression': LogisticRegression(
            solver='lbfgs', multi_class='multinomial',
            class_weight='balanced', max_iter=1000, random_state=42
        ),
        'SVM_RBF': SVC(
            kernel='rbf', probability=True, class_weight='balanced', random_state=42
        ),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, random_state=42
        )
    }

    results = []

    for name, clf in classifiers.items():
        print(f"\n🔍 Testing {name}")

        # Create pipeline
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', clf)
        ])

        start_time = time.time()

        # Quick cross-validation on training set
        cv_scores = cross_val_score(
            pipeline, X_tr, y_tr,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            scoring=make_scorer(balanced_accuracy_score),
            n_jobs=-1
        )

        # Fit and evaluate on validation
        pipeline.fit(X_tr, y_tr)
        val_pred = pipeline.predict(X_val)
        val_balanced_acc = balanced_accuracy_score(y_val, val_pred)
        val_f1 = f1_score(y_val, val_pred, average='macro')

        training_time = time.time() - start_time

        print(f"   ✅ CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        print(f"   ✅ Val Balanced Acc: {val_balanced_acc:.4f}")
        print(f"   ✅ Val F1 Macro: {val_f1:.4f}")
        print(f"   ⏱️  Time: {training_time:.1f}s")

        results.append({
            'name': name,
            'cv_score': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'val_balanced_accuracy': val_balanced_acc,
            'val_f1_macro': val_f1,
            'training_time': training_time,
            'model': pipeline
        })

    # Sort by validation balanced accuracy
    results.sort(key=lambda x: x['val_balanced_accuracy'], reverse=True)

    # Print ranking
    print("\n" + "=" * 50)
    print("🏆 QUICK RESULTS RANKING")
    print("=" * 50)

    for i, result in enumerate(results, 1):
        emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
        print(f"{emoji} {i}. {result['name']:<18} Val Score: {result['val_balanced_accuracy']:.4f}")

    # Test winner on test set
    winner = results[0]
    print(f"\n🚀 TESTING WINNER: {winner['name']}")
    print("-" * 30)

    test_pred = winner['model'].predict(X_test)
    test_accuracy = accuracy_score(y_test, test_pred)
    test_balanced_acc = balanced_accuracy_score(y_test, test_pred)
    test_f1_macro = f1_score(y_test, test_pred, average='macro')
    test_f1_weighted = f1_score(y_test, test_pred, average='weighted')

    print(f"📈 Test Accuracy: {test_accuracy:.4f}")
    print(f"📈 Test Balanced Accuracy: {test_balanced_acc:.4f}")
    print(f"📈 Test F1 Macro: {test_f1_macro:.4f}")
    print(f"📈 Test F1 Weighted: {test_f1_weighted:.4f}")

    # Compare with LogisticRegression
    lr_result = next((r for r in results if r['name'] == 'LogisticRegression'), None)
    if lr_result and winner['name'] != 'LogisticRegression':
        improvement = ((winner['val_balanced_accuracy'] - lr_result['val_balanced_accuracy'])
                      / lr_result['val_balanced_accuracy']) * 100
        print(f"📊 Improvement over LogisticRegression: {improvement:+.2f}%")
    elif winner['name'] == 'LogisticRegression':
        print(f"📊 LogisticRegression is the winner! 🎯")

    # Save summary
    summary = {
        'winner': winner['name'],
        'test_metrics': {
            'accuracy': test_accuracy,
            'balanced_accuracy': test_balanced_acc,
            'f1_macro': test_f1_macro,
            'f1_weighted': test_f1_weighted
        },
        'ranking': [
            {
                'name': r['name'],
                'val_balanced_accuracy': r['val_balanced_accuracy'],
                'val_f1_macro': r['val_f1_macro'],
                'training_time': r['training_time']
            } for r in results
        ]
    }

    with open('ultra_quick_results.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n💾 Results saved to ultra_quick_results.json")
    print(f"\n🎯 FINAL ANSWER: {winner['name']} is the best classifier!")
    print(f"🎯 Test Performance: {test_balanced_acc:.4f} balanced accuracy")

    return results

if __name__ == "__main__":
    # Check files exist
    if not os.path.exists('gemma_train.csv') or not os.path.exists('gemma_test.csv'):
        print("❌ Dataset files not found")
        exit(1)

    results = test_classifiers()