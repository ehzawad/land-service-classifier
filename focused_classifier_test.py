#!/usr/bin/env python3
"""
Focused Classifier Test - Top 3 Candidates for Bengali Text Classification
Tests only the most promising classifiers with optimized parameters
"""

import numpy as np
import pandas as pd
import csv
import json
import os
import hashlib
import unicodedata
import re
import time
from typing import List, Tuple, Dict, Any
from sentence_transformers import SentenceTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score, make_scorer

# Top 3 classifier candidates
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier

import warnings
warnings.filterwarnings('ignore')

class FocusedClassifierTest:
    """Test only the top 3 most promising classifiers"""

    def __init__(self):
        """Initialize with pre-loaded embeddings for speed"""
        print("Loading EmbeddingGemma for focused classifier test...")
        self.model = SentenceTransformer("google/embeddinggemma-300m")

        self.label2id = {'KHATIYAN': 0, 'LDT': 1, 'LSG': 2, 'MUTATION': 3}
        self.id2label = {0: 'KHATIYAN', 1: 'LDT', 2: 'LSG', 3: 'MUTATION'}

        # Bengali stop words
        self.bengali_stops = {
            'কি', 'কী', 'এর', 'একটি', 'হয়', 'করা', 'করে',
            'থেকে', 'এবং', 'বা', 'যে', 'যা', 'সেই', 'এই'
        }

        # Top 3 classifiers with focused parameter grids
        self.classifiers = {
            'LogisticRegression': {
                'model': LogisticRegression(
                    solver='lbfgs', multi_class='multinomial',
                    max_iter=2000, random_state=42
                ),
                'params': {
                    'C': [0.25, 0.5, 1.0, 2.0, 4.0],
                    'class_weight': ['balanced', None]
                }
            },
            'SVM_RBF': {
                'model': SVC(
                    kernel='rbf', probability=True, random_state=42
                ),
                'params': {
                    'C': [0.5, 1.0, 2.0, 4.0],
                    'gamma': ['scale', 0.001, 0.01, 0.1],
                    'class_weight': ['balanced', None]
                }
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'learning_rate': [0.05, 0.1, 0.15, 0.2],
                    'max_depth': [3, 5, 7],
                    'subsample': [0.8, 1.0]
                }
            }
        }

    def enhanced_normalize_text(self, text: str) -> str:
        """Enhanced Bengali text normalization"""
        normalized = unicodedata.normalize('NFC', text)
        normalized = normalized.lower()
        normalized = re.sub(r'[^\u0980-\u09FF\s]', ' ', normalized)
        normalized = re.sub(r'\s+', ' ', normalized)
        words = normalized.split()
        words = [w for w in words if w not in self.bengali_stops and len(w) > 1]
        return ' '.join(words).strip()

    def create_text_groups(self, texts: List[str]) -> np.ndarray:
        """Create text groups for leakage prevention"""
        groups = []
        for text in texts:
            normalized = self.enhanced_normalize_text(text)
            text_hash = hashlib.md5(normalized.encode('utf-8')).hexdigest()
            groups.append(text_hash)

        unique_groups = list(set(groups))
        group_to_id = {group: i for i, group in enumerate(unique_groups)}
        return np.array([group_to_id[group] for group in groups])

    def load_and_encode(self, filepath: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Load dataset and generate embeddings"""
        print(f"Loading and encoding: {filepath}")

        questions, categories = [], []
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                questions.append(row['question'])
                categories.append(row['category'])

        # Generate embeddings
        prompted_texts = [f"task: classification | query: {text}" for text in questions]
        X = self.model.encode(prompted_texts, show_progress_bar=True,
                             batch_size=32, normalize_embeddings=True)

        y = np.array([self.label2id[cat] for cat in categories])

        print(f"   Samples: {len(questions)}, Embeddings: {X.shape[1]}D")
        return X, y, questions

    def test_classifier(self, name: str, classifier_info: Dict,
                       X_train: np.ndarray, y_train: np.ndarray, groups: np.ndarray,
                       X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """Test a single classifier with comprehensive evaluation"""
        print(f"\n🔍 Testing {name}")

        # Create pipeline with StandardScaler
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', classifier_info['model'])
        ])

        # Add classifier__ prefix to parameters
        param_grid = {f'classifier__{k}': v for k, v in classifier_info['params'].items()}

        try:
            # Cross-validation with groups
            cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

            grid_search = GridSearchCV(
                pipeline, param_grid,
                scoring=make_scorer(balanced_accuracy_score),
                cv=cv, n_jobs=-1, refit=True, verbose=0
            )

            start_time = time.time()
            grid_search.fit(X_train, y_train, groups=groups)
            training_time = time.time() - start_time

            # Validation metrics
            val_accuracy = grid_search.score(X_val, y_val)
            val_pred = grid_search.predict(X_val)
            val_balanced_acc = balanced_accuracy_score(y_val, val_pred)
            val_f1_macro = f1_score(y_val, val_pred, average='macro')
            val_f1_weighted = f1_score(y_val, val_pred, average='weighted')

            print(f"   ✅ CV Score: {grid_search.best_score_:.4f}")
            print(f"   ✅ Val Balanced Acc: {val_balanced_acc:.4f}")
            print(f"   ✅ Val F1 Macro: {val_f1_macro:.4f}")
            print(f"   ⏱️  Training Time: {training_time:.1f}s")
            print(f"   🎛️  Best Params: {grid_search.best_params_}")

            return {
                'name': name,
                'cv_score': grid_search.best_score_,
                'val_accuracy': val_accuracy,
                'val_balanced_accuracy': val_balanced_acc,
                'val_f1_macro': val_f1_macro,
                'val_f1_weighted': val_f1_weighted,
                'training_time': training_time,
                'best_params': grid_search.best_params_,
                'model': grid_search
            }

        except Exception as e:
            print(f"   ❌ Error: {str(e)}")
            return None

    def run_focused_test(self):
        """Run focused test on top 3 classifiers"""
        print("=" * 70)
        print("🎯 FOCUSED CLASSIFIER TEST - TOP 3 CANDIDATES")
        print("=" * 70)

        # Load and encode training data
        X_train_full, y_train_full, questions = self.load_and_encode('gemma_train.csv')

        # Create groups for leakage prevention
        groups_full = self.create_text_groups(questions)

        # Train/validation split
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full, test_size=0.2,
            stratify=y_train_full, random_state=42
        )

        # Create groups for training set
        questions_train = questions[:len(X_train)]
        groups_train = self.create_text_groups(questions_train)

        print(f"📊 Train: {len(X_train)}, Validation: {len(X_val)}")

        # Test all classifiers
        results = []

        for name, classifier_info in self.classifiers.items():
            result = self.test_classifier(
                name, classifier_info, X_train, y_train, groups_train, X_val, y_val
            )
            if result:
                results.append(result)

        # Sort by validation balanced accuracy
        results.sort(key=lambda x: x['val_balanced_accuracy'], reverse=True)

        # Results summary
        print("\n" + "=" * 70)
        print("🏆 RESULTS RANKING")
        print("=" * 70)

        print(f"{'🥇 Rank':<8} {'Classifier':<18} {'Val Bal Acc':<12} {'Val F1':<10} {'Time':<8}")
        print("-" * 70)

        for i, result in enumerate(results, 1):
            emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
            print(f"{emoji} {i:<6} {result['name']:<18} "
                  f"{result['val_balanced_accuracy']:<12.4f} "
                  f"{result['val_f1_macro']:<10.4f} "
                  f"{result['training_time']:<8.1f}s")

        # Test best classifier on test set
        if results:
            print(f"\n🚀 TESTING WINNER ON TEST SET")
            print("=" * 40)

            best_result = results[0]
            best_model = best_result['model']

            # Load test data
            X_test, y_test, _ = self.load_and_encode('gemma_test.csv')

            # Final evaluation
            test_accuracy = best_model.score(X_test, y_test)
            test_pred = best_model.predict(X_test)
            test_balanced_acc = balanced_accuracy_score(y_test, test_pred)
            test_f1_macro = f1_score(y_test, test_pred, average='macro')
            test_f1_weighted = f1_score(y_test, test_pred, average='weighted')

            print(f"🏆 Winner: {best_result['name']}")
            print(f"📈 Test Accuracy: {test_accuracy:.4f}")
            print(f"📈 Test Balanced Accuracy: {test_balanced_acc:.4f}")
            print(f"📈 Test F1 Macro: {test_f1_macro:.4f}")
            print(f"📈 Test F1 Weighted: {test_f1_weighted:.4f}")

            # Compare with LogisticRegression
            lr_result = next((r for r in results if r['name'] == 'LogisticRegression'), None)
            if lr_result and best_result['name'] != 'LogisticRegression':
                improvement = ((best_result['val_balanced_accuracy'] - lr_result['val_balanced_accuracy'])
                              / lr_result['val_balanced_accuracy']) * 100
                print(f"📊 Improvement over LogisticRegression: {improvement:+.2f}%")
            elif best_result['name'] == 'LogisticRegression':
                print(f"📊 LogisticRegression remains the best choice!")

            # Save results
            summary = {
                'winner': best_result['name'],
                'test_metrics': {
                    'accuracy': test_accuracy,
                    'balanced_accuracy': test_balanced_acc,
                    'f1_macro': test_f1_macro,
                    'f1_weighted': test_f1_weighted
                },
                'best_params': best_result['best_params'],
                'all_results': [
                    {
                        'name': r['name'],
                        'val_balanced_accuracy': r['val_balanced_accuracy'],
                        'val_f1_macro': r['val_f1_macro'],
                        'training_time': r['training_time']
                    } for r in results
                ]
            }

            with open('focused_classifier_results.json', 'w') as f:
                json.dump(summary, f, indent=2)

            print(f"\n💾 Results saved to focused_classifier_results.json")

        return results

def main():
    """Main function"""
    if not os.path.exists('gemma_train.csv') or not os.path.exists('gemma_test.csv'):
        print("❌ Training or test dataset not found.")
        return

    tester = FocusedClassifierTest()
    results = tester.run_focused_test()

    if results:
        print(f"\n🎯 Final Winner: {results[0]['name']}")
        print(f"🎯 Best Validation Score: {results[0]['val_balanced_accuracy']:.4f}")

if __name__ == "__main__":
    main()