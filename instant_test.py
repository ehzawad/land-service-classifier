#!/usr/bin/env python3
"""
INSTANT Classifier Test - No CV, just train/val split
Get results in under 30 seconds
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
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score

# Top 3 classifier candidates
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier

import warnings
warnings.filterwarnings('ignore')

def instant_test():
    """Instant test with no cross-validation"""
    print("⚡ INSTANT CLASSIFIER TEST - NO CV")
    print("=" * 40)

    # Check for cached embeddings first
    if os.path.exists('train_embeddings.pkl') and os.path.exists('test_embeddings.pkl'):
        print("📁 Loading cached embeddings...")

        with open('train_embeddings.pkl', 'rb') as f:
            train_data = pickle.load(f)
        X_train, y_train = train_data['X'], train_data['y']

        with open('test_embeddings.pkl', 'rb') as f:
            test_data = pickle.load(f)
        X_test, y_test = test_data['X'], test_data['y']

    else:
        print("❌ No cached embeddings found. Run ultra_quick_test.py first to generate embeddings.")
        return

    print(f"📊 Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    # Simple train/validation split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
    )

    # Define classifiers with default/good parameters
    classifiers = {
        'LogisticRegression': LogisticRegression(
            C=1.0, solver='lbfgs', multi_class='multinomial',
            class_weight='balanced', max_iter=1000, random_state=42
        ),
        'SVM_RBF': SVC(
            C=2.0, kernel='rbf', gamma='scale', probability=True,
            class_weight='balanced', random_state=42
        ),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
        )
    }

    # Scaler
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    results = []

    for name, clf in classifiers.items():
        print(f"\n🔍 {name}")

        start_time = time.time()

        # Fit
        clf.fit(X_tr_scaled, y_tr)

        # Predict on validation
        val_pred = clf.predict(X_val_scaled)
        val_accuracy = accuracy_score(y_val, val_pred)
        val_balanced_acc = balanced_accuracy_score(y_val, val_pred)
        val_f1 = f1_score(y_val, val_pred, average='macro')

        training_time = time.time() - start_time

        print(f"   ✅ Val Accuracy: {val_accuracy:.4f}")
        print(f"   ✅ Val Balanced Acc: {val_balanced_acc:.4f}")
        print(f"   ✅ Val F1 Macro: {val_f1:.4f}")
        print(f"   ⏱️  Time: {training_time:.1f}s")

        results.append({
            'name': name,
            'val_accuracy': val_accuracy,
            'val_balanced_accuracy': val_balanced_acc,
            'val_f1_macro': val_f1,
            'training_time': training_time,
            'model': clf
        })

    # Sort by validation balanced accuracy
    results.sort(key=lambda x: x['val_balanced_accuracy'], reverse=True)

    # Print ranking
    print("\n" + "=" * 40)
    print("🏆 INSTANT RESULTS")
    print("=" * 40)

    for i, result in enumerate(results, 1):
        emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
        print(f"{emoji} {result['name']:<18} {result['val_balanced_accuracy']:.4f}")

    # Test winner on test set
    winner = results[0]
    print(f"\n🚀 WINNER: {winner['name']}")
    print("-" * 25)

    test_pred = winner['model'].predict(X_test_scaled)
    test_accuracy = accuracy_score(y_test, test_pred)
    test_balanced_acc = balanced_accuracy_score(y_test, test_pred)
    test_f1_macro = f1_score(y_test, test_pred, average='macro')
    test_f1_weighted = f1_score(y_test, test_pred, average='weighted')

    print(f"📈 Test Accuracy: {test_accuracy:.4f}")
    print(f"📈 Test Balanced Accuracy: {test_balanced_acc:.4f}")
    print(f"📈 Test F1 Macro: {test_f1_macro:.4f}")
    print(f"📈 Test F1 Weighted: {test_f1_weighted:.4f}")

    # Check improvement over LogisticRegression
    lr_result = next((r for r in results if r['name'] == 'LogisticRegression'), None)
    if lr_result and winner['name'] != 'LogisticRegression':
        improvement = ((winner['val_balanced_accuracy'] - lr_result['val_balanced_accuracy'])
                      / lr_result['val_balanced_accuracy']) * 100
        print(f"📊 Improvement over LogisticRegression: {improvement:+.2f}%")
    elif winner['name'] == 'LogisticRegression':
        print(f"📊 LogisticRegression is the winner! 🎯")

    # Save results
    summary = {
        'winner': winner['name'],
        'test_balanced_accuracy': test_balanced_acc,
        'test_f1_macro': test_f1_macro,
        'ranking': [
            {
                'name': r['name'],
                'val_balanced_accuracy': r['val_balanced_accuracy'],
                'val_f1_macro': r['val_f1_macro']
            } for r in results
        ]
    }

    with open('instant_results.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n🎯 FINAL ANSWER: {winner['name']}")
    print(f"🎯 Test Performance: {test_balanced_acc:.4f}")
    print(f"💾 Results saved to instant_results.json")

    return results

if __name__ == "__main__":
    results = instant_test()