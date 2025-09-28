#!/usr/bin/env python3
"""
Quick Classifier Comparison for Bengali Land Service Classification
Tests multiple scikit-learn algorithms with reduced parameter grids for faster results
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
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.metrics import (
    make_scorer, balanced_accuracy_score, f1_score, log_loss,
    confusion_matrix, classification_report, accuracy_score
)

# Import multiple classifiers for comparison
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB

import warnings
warnings.filterwarnings('ignore')

class QuickClassifierComparison:
    """Quick comparison of multiple classifiers with reduced parameter grids"""

    def __init__(self, model_name="google/embeddinggemma-300m"):
        """Initialize with EmbeddingGemma and selected classifiers"""
        print(f"Loading EmbeddingGemma: {model_name}")
        self.model = SentenceTransformer(model_name)
        print("EmbeddingGemma loaded successfully.")

        # Categories
        self.label2id = {
            'KHATIYAN': 0,
            'LDT': 1,
            'LSG': 2,
            'MUTATION': 3
        }
        self.id2label = {0: 'KHATIYAN', 1: 'LDT', 2: 'LSG', 3: 'MUTATION'}

        self.category_full_names = {
            "KHATIYAN": "Khatian Services",
            "LDT": "Land Development Tax",
            "LSG": "Land Services Gateway",
            "MUTATION": "Mutation (Name Transfer)"
        }

        # Bengali stop words for enhanced normalization
        self.bengali_stops = {
            'কি', 'কী', 'এর', 'একটি', 'হয়', 'করা', 'করে',
            'থেকে', 'এবং', 'বা', 'যে', 'যা', 'সেই', 'এই'
        }

        # Define classifiers with reduced parameter grids for speed
        self.classifiers = {
            'LogisticRegression': {
                'classifier': LogisticRegression(
                    solver='lbfgs', multi_class='multinomial',
                    max_iter=2000, random_state=42
                ),
                'params': {
                    'classifier__C': [0.25, 1.0, 4.0],
                    'classifier__class_weight': ['balanced']
                }
            },
            'KNeighborsClassifier': {
                'classifier': KNeighborsClassifier(),
                'params': {
                    'classifier__n_neighbors': [5, 11],
                    'classifier__weights': ['uniform', 'distance'],
                    'classifier__metric': ['euclidean', 'cosine']
                }
            },
            'SVM_Linear': {
                'classifier': SVC(kernel='linear', probability=True, random_state=42),
                'params': {
                    'classifier__C': [0.5, 2.0],
                    'classifier__class_weight': ['balanced']
                }
            },
            'SVM_RBF': {
                'classifier': SVC(kernel='rbf', probability=True, random_state=42),
                'params': {
                    'classifier__C': [1.0, 2.0],
                    'classifier__gamma': ['scale', 0.01],
                    'classifier__class_weight': ['balanced']
                }
            },
            'RandomForest': {
                'classifier': RandomForestClassifier(random_state=42),
                'params': {
                    'classifier__n_estimators': [100, 200],
                    'classifier__max_depth': [20, None],
                    'classifier__class_weight': ['balanced']
                }
            },
            'MLPClassifier': {
                'classifier': MLPClassifier(
                    max_iter=500, random_state=42,
                    early_stopping=True, validation_fraction=0.1
                ),
                'params': {
                    'classifier__hidden_layer_sizes': [(100,), (100, 50)],
                    'classifier__alpha': [0.001, 0.01]
                }
            },
            'GradientBoosting': {
                'classifier': GradientBoostingClassifier(random_state=42),
                'params': {
                    'classifier__n_estimators': [100, 200],
                    'classifier__learning_rate': [0.1, 0.2],
                    'classifier__max_depth': [3, 5]
                }
            },
            'GaussianNB': {
                'classifier': GaussianNB(),
                'params': {
                    'classifier__var_smoothing': [1e-9, 1e-7]
                }
            }
        }

    def enhanced_normalize_text(self, text: str) -> str:
        """Enhanced Bengali text normalization with stop word removal"""
        normalized = unicodedata.normalize('NFC', text)
        normalized = normalized.lower()
        normalized = re.sub(r'[^\u0980-\u09FF\s]', ' ', normalized)
        normalized = re.sub(r'\s+', ' ', normalized)
        words = normalized.split()
        words = [w for w in words if w not in self.bengali_stops and len(w) > 1]
        return ' '.join(words).strip()

    def create_enhanced_text_groups(self, texts: List[str]) -> np.ndarray:
        """Enhanced grouping with better Bengali text normalization"""
        groups = []
        for text in texts:
            normalized = self.enhanced_normalize_text(text)
            text_hash = hashlib.md5(normalized.encode('utf-8')).hexdigest()
            groups.append(text_hash)

        unique_groups = list(set(groups))
        group_to_id = {group: i for i, group in enumerate(unique_groups)}
        group_ids = np.array([group_to_id[group] for group in groups])

        print(f"Enhanced grouping: {len(unique_groups)} unique groups from {len(texts)} samples")
        return group_ids

    def encode_with_normalization(self, texts: List[str]) -> np.ndarray:
        """Encode with embedding normalization for better similarity"""
        prompted_texts = [f"task: classification | query: {text}" for text in texts]

        embeddings = self.model.encode(
            prompted_texts,
            show_progress_bar=True,
            batch_size=32,
            normalize_embeddings=True
        )

        return embeddings

    def load_dataset(self, filepath: str) -> Tuple[List[str], List[str]]:
        """Load dataset with enhanced analysis"""
        print(f"Loading data: {filepath}")
        questions, categories = [], []

        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                questions.append(row['question'])
                categories.append(row['category'])

        print(f"   Loaded {len(questions)} samples")
        return questions, categories

    def test_single_classifier(self, name: str, classifier_info: Dict,
                              X_train: np.ndarray, y_train: np.ndarray,
                              groups_train: np.ndarray,
                              X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """Test a single classifier with StandardScaler only"""
        print(f"\n=== Testing {name} ===")

        # Create pipeline with StandardScaler (best from previous experiments)
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', classifier_info['classifier'])
        ])

        try:
            # Cross-validation setup (reduced splits for speed)
            cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

            # Grid search
            grid_search = GridSearchCV(
                pipeline,
                param_grid=classifier_info['params'],
                scoring=make_scorer(balanced_accuracy_score),
                cv=cv,
                n_jobs=-1,
                refit=True,
                verbose=0
            )

            start_time = time.time()
            grid_search.fit(X_train, y_train, groups=groups_train)
            training_time = time.time() - start_time

            # Evaluate on validation set
            val_accuracy = grid_search.score(X_val, y_val)
            val_pred = grid_search.predict(X_val)
            val_balanced_acc = balanced_accuracy_score(y_val, val_pred)
            val_f1_macro = f1_score(y_val, val_pred, average='macro')

            print(f"    Best params: {grid_search.best_params_}")
            print(f"    CV Score: {grid_search.best_score_:.4f}")
            print(f"    Val Accuracy: {val_accuracy:.4f}")
            print(f"    Val Balanced Acc: {val_balanced_acc:.4f}")
            print(f"    Training Time: {training_time:.2f}s")

            return {
                'name': name,
                'best_params': grid_search.best_params_,
                'cv_score': grid_search.best_score_,
                'val_accuracy': val_accuracy,
                'val_balanced_accuracy': val_balanced_acc,
                'val_f1_macro': val_f1_macro,
                'training_time': training_time,
                'model': grid_search
            }

        except Exception as e:
            print(f"    Error: {str(e)}")
            return None

    def run_quick_comparison(self, train_file: str, test_file: str):
        """Run quick comparison of selected classifiers"""
        print("=" * 80)
        print("QUICK CLASSIFIER COMPARISON")
        print("=" * 80)

        # Load training data
        train_questions, train_categories = self.load_dataset(train_file)

        # Generate embeddings
        print("\nGenerating embeddings...")
        X_full = self.encode_with_normalization(train_questions)
        print(f"   Embedding dimension: {X_full.shape[1]}")

        # Convert labels
        y_full = np.array([self.label2id[cat] for cat in train_categories])

        # Create enhanced groups
        groups_full = self.create_enhanced_text_groups(train_questions)

        # Create train/validation split
        print("Creating train/validation split...")
        X_train, X_val, y_train, y_val = train_test_split(
            X_full, y_full, test_size=0.2, stratify=y_full, random_state=42
        )

        questions_train = [train_questions[i] for i in range(len(train_questions))
                          if i < len(X_train)]
        groups_train = self.create_enhanced_text_groups(questions_train)

        print(f"   Train: {len(X_train)} samples")
        print(f"   Validation: {len(X_val)} samples")

        # Test all classifiers
        results = []

        for name, classifier_info in self.classifiers.items():
            try:
                result = self.test_single_classifier(
                    name, classifier_info, X_train, y_train, groups_train, X_val, y_val
                )
                if result:
                    results.append(result)
            except Exception as e:
                print(f"Error testing {name}: {str(e)}")
                continue

        # Sort results by validation balanced accuracy
        results.sort(key=lambda x: x['val_balanced_accuracy'], reverse=True)

        # Print summary
        print("\n" + "=" * 80)
        print("QUICK COMPARISON RESULTS")
        print("=" * 80)

        print(f"{'Rank':<4} {'Classifier':<20} {'Val Bal Acc':<12} {'Val F1':<10} {'Time':<8}")
        print("-" * 65)

        for i, result in enumerate(results, 1):
            print(f"{i:<4} {result['name']:<20} "
                  f"{result['val_balanced_accuracy']:<12.4f} "
                  f"{result['val_f1_macro']:<10.4f} "
                  f"{result['training_time']:<8.2f}s")

        # Test best classifier on test set
        if results:
            print(f"\n=== TESTING BEST CLASSIFIER ON TEST SET ===")
            best_result = results[0]
            best_model = best_result['model']

            # Load test data
            test_questions, test_categories = self.load_dataset(test_file)
            X_test = self.encode_with_normalization(test_questions)
            y_test = np.array([self.label2id[cat] for cat in test_categories])

            # Test performance
            test_accuracy = best_model.score(X_test, y_test)
            test_pred = best_model.predict(X_test)
            test_balanced_acc = balanced_accuracy_score(y_test, test_pred)
            test_f1_macro = f1_score(y_test, test_pred, average='macro')

            print(f"Best Classifier: {best_result['name']}")
            print(f"Test Accuracy: {test_accuracy:.4f}")
            print(f"Test Balanced Accuracy: {test_balanced_acc:.4f}")
            print(f"Test F1 Macro: {test_f1_macro:.4f}")

            # Compare with LogisticRegression baseline
            lr_result = next((r for r in results if r['name'] == 'LogisticRegression'), None)
            if lr_result and best_result['name'] != 'LogisticRegression':
                improvement = ((best_result['val_balanced_accuracy'] - lr_result['val_balanced_accuracy'])
                              / lr_result['val_balanced_accuracy']) * 100
                print(f"\nImprovement over LogisticRegression: {improvement:+.2f}%")
            else:
                print(f"\nLogisticRegression is the best classifier!")

            # Save summary
            summary = {
                'best_classifier': best_result['name'],
                'test_accuracy': test_accuracy,
                'test_balanced_accuracy': test_balanced_acc,
                'test_f1_macro': test_f1_macro,
                'all_results': [{
                    'name': r['name'],
                    'val_balanced_accuracy': r['val_balanced_accuracy'],
                    'val_f1_macro': r['val_f1_macro'],
                    'training_time': r['training_time']
                } for r in results]
            }

            with open("quick_classifier_comparison_results.json", 'w') as f:
                json.dump(summary, f, indent=2)

            print(f"\nResults saved to quick_classifier_comparison_results.json")

        return results

def main():
    """Main function"""
    train_file = 'gemma_train.csv'
    test_file = 'gemma_test.csv'

    if not os.path.exists(train_file) or not os.path.exists(test_file):
        print("Training or test dataset not found.")
        return

    # Initialize comparison framework
    comparison = QuickClassifierComparison()

    # Run quick comparison
    results = comparison.run_quick_comparison(train_file, test_file)

    if results:
        print(f"\n🎯 Best classifier: {results[0]['name']}")
        print(f"🎯 Validation Balanced Accuracy: {results[0]['val_balanced_accuracy']:.4f}")

if __name__ == "__main__":
    main()