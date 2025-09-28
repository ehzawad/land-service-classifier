#!/usr/bin/env python3
"""
Comprehensive Classifier Comparison for Bengali Land Service Classification
Tests multiple scikit-learn algorithms to find the best decision boundaries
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
from sklearn.preprocessing import StandardScaler, Normalizer, MinMaxScaler
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    make_scorer, balanced_accuracy_score, f1_score, log_loss,
    confusion_matrix, classification_report, accuracy_score
)

# Import multiple classifiers for comparison
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier

import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class ClassifierComparison:
    """Comprehensive comparison of multiple classifiers for Bengali text classification"""

    def __init__(self, model_name="google/embeddinggemma-300m"):
        """Initialize with EmbeddingGemma and all classifiers to test"""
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

        # Define classifiers to test with their parameter grids
        self.classifiers = {
            'LogisticRegression': {
                'classifier': LogisticRegression(
                    solver='lbfgs',
                    multi_class='multinomial',
                    max_iter=2000,
                    random_state=42
                ),
                'params': {
                    'classifier__C': [0.1, 0.5, 1.0, 2.0, 4.0],
                    'classifier__class_weight': ['balanced', None]
                }
            },
            'KNeighborsClassifier': {
                'classifier': KNeighborsClassifier(),
                'params': {
                    'classifier__n_neighbors': [3, 5, 7, 11, 15],
                    'classifier__weights': ['uniform', 'distance'],
                    'classifier__metric': ['euclidean', 'manhattan', 'cosine']
                }
            },
            'SVM_Linear': {
                'classifier': SVC(kernel='linear', probability=True, random_state=42),
                'params': {
                    'classifier__C': [0.1, 0.5, 1.0, 2.0, 4.0],
                    'classifier__class_weight': ['balanced', None]
                }
            },
            'SVM_RBF': {
                'classifier': SVC(kernel='rbf', probability=True, random_state=42),
                'params': {
                    'classifier__C': [0.1, 0.5, 1.0, 2.0],
                    'classifier__gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                    'classifier__class_weight': ['balanced', None]
                }
            },
            'RandomForest': {
                'classifier': RandomForestClassifier(random_state=42),
                'params': {
                    'classifier__n_estimators': [50, 100, 200],
                    'classifier__max_depth': [None, 10, 20, 30],
                    'classifier__min_samples_split': [2, 5, 10],
                    'classifier__class_weight': ['balanced', None]
                }
            },
            'MLPClassifier': {
                'classifier': MLPClassifier(
                    max_iter=1000,
                    random_state=42,
                    early_stopping=True,
                    validation_fraction=0.1
                ),
                'params': {
                    'classifier__hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
                    'classifier__alpha': [0.0001, 0.001, 0.01],
                    'classifier__learning_rate': ['constant', 'adaptive']
                }
            },
            'GradientBoosting': {
                'classifier': GradientBoostingClassifier(random_state=42),
                'params': {
                    'classifier__n_estimators': [50, 100, 200],
                    'classifier__learning_rate': [0.01, 0.1, 0.2],
                    'classifier__max_depth': [3, 5, 7]
                }
            },
            'AdaBoost': {
                'classifier': AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(max_depth=1),
                    random_state=42
                ),
                'params': {
                    'classifier__n_estimators': [50, 100, 200],
                    'classifier__learning_rate': [0.5, 1.0, 1.5]
                }
            },
            'GaussianNB': {
                'classifier': GaussianNB(),
                'params': {
                    'classifier__var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
                }
            },
            'QDA': {
                'classifier': QuadraticDiscriminantAnalysis(),
                'params': {
                    'classifier__reg_param': [0.0, 0.01, 0.1, 0.5]
                }
            }
        }

        # Test different scalers
        self.scalers = {
            'StandardScaler': StandardScaler(),
            'Normalizer_L2': Normalizer(norm='l2'),
            'MinMaxScaler': MinMaxScaler()
        }

    def enhanced_normalize_text(self, text: str) -> str:
        """Enhanced Bengali text normalization with stop word removal"""
        # Unicode normalization (NFC)
        normalized = unicodedata.normalize('NFC', text)

        # Convert to lowercase
        normalized = normalized.lower()

        # Keep only Bengali Unicode range and whitespace
        normalized = re.sub(r'[^\u0980-\u09FF\s]', ' ', normalized)

        # Collapse multiple whitespace
        normalized = re.sub(r'\s+', ' ', normalized)

        # Remove Bengali stop words
        words = normalized.split()
        words = [w for w in words if w not in self.bengali_stops and len(w) > 1]

        return ' '.join(words).strip()

    def create_enhanced_text_groups(self, texts: List[str]) -> np.ndarray:
        """Enhanced grouping with better Bengali text normalization"""
        groups = []
        for text in texts:
            normalized = self.enhanced_normalize_text(text)
            # Create hash of normalized text
            text_hash = hashlib.md5(normalized.encode('utf-8')).hexdigest()
            groups.append(text_hash)

        # Convert to integer group IDs
        unique_groups = list(set(groups))
        group_to_id = {group: i for i, group in enumerate(unique_groups)}
        group_ids = np.array([group_to_id[group] for group in groups])

        print(f"Enhanced grouping: {len(unique_groups)} unique groups from {len(texts)} samples")
        return group_ids

    def encode_with_normalization(self, texts: List[str]) -> np.ndarray:
        """Encode with embedding normalization for better similarity"""
        # Simple task prompt
        prompted_texts = [f"task: classification | query: {text}" for text in texts]

        embeddings = self.model.encode(
            prompted_texts,
            show_progress_bar=True,
            batch_size=32,
            normalize_embeddings=True  # L2 normalization for stable training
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

        from collections import Counter
        distribution = Counter(categories)
        print(f"   Class distribution: {dict(distribution)}")

        return questions, categories

    def compare_single_classifier(self, name: str, classifier_info: Dict,
                                 X_train: np.ndarray, y_train: np.ndarray,
                                 groups_train: np.ndarray,
                                 X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """Compare a single classifier with different scalers"""
        print(f"\n=== Testing {name} ===")

        results = []

        for scaler_name, scaler in self.scalers.items():
            print(f"  Testing with {scaler_name}...")

            # Create pipeline
            pipeline = Pipeline([
                ('scaler', scaler),
                ('classifier', classifier_info['classifier'])
            ])

            # Create parameter grid
            param_grid = {}
            for key, values in classifier_info['params'].items():
                param_grid[key] = values

            # Add scaler to grid (fixed for this iteration)

            try:
                # Cross-validation setup
                cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

                # Grid search
                grid_search = GridSearchCV(
                    pipeline,
                    param_grid=param_grid,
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

                # Calculate prediction probabilities for calibration assessment
                try:
                    val_proba = grid_search.predict_proba(X_val)
                    val_log_loss = log_loss(y_val, val_proba)
                except:
                    val_log_loss = float('inf')

                results.append({
                    'scaler': scaler_name,
                    'best_params': grid_search.best_params_,
                    'cv_score': grid_search.best_score_,
                    'val_accuracy': val_accuracy,
                    'val_balanced_accuracy': val_balanced_acc,
                    'val_f1_macro': val_f1_macro,
                    'val_log_loss': val_log_loss,
                    'training_time': training_time,
                    'grid_search': grid_search
                })

                print(f"    CV Score: {grid_search.best_score_:.4f}")
                print(f"    Val Accuracy: {val_accuracy:.4f}")
                print(f"    Val Balanced Acc: {val_balanced_acc:.4f}")
                print(f"    Training Time: {training_time:.2f}s")

            except Exception as e:
                print(f"    Error with {scaler_name}: {str(e)}")
                continue

        if not results:
            return None

        # Find best configuration
        best_result = max(results, key=lambda x: x['val_balanced_accuracy'])

        return {
            'name': name,
            'best_config': best_result,
            'all_configs': results
        }

    def run_comprehensive_comparison(self, train_file: str, test_file: str,
                                   output_dir: str = "./classifier_comparison_results"):
        """Run comprehensive comparison of all classifiers"""
        print("=" * 80)
        print("COMPREHENSIVE CLASSIFIER COMPARISON")
        print("=" * 80)

        # Load training data
        train_questions, train_categories = self.load_dataset(train_file)

        # Generate embeddings
        print("\nGenerating embeddings with normalization...")
        X_full = self.encode_with_normalization(train_questions)
        print(f"   Embedding dimension: {X_full.shape[1]}")

        # Convert labels
        y_full = np.array([self.label2id[cat] for cat in train_categories])

        # Create enhanced groups for leakage prevention
        print("Creating enhanced text groups...")
        groups_full = self.create_enhanced_text_groups(train_questions)

        # Create train/validation split
        print("Creating stratified train/validation split...")
        X_train, X_val, y_train, y_val = train_test_split(
            X_full, y_full,
            test_size=0.2,
            stratify=y_full,
            random_state=42
        )

        # Split groups accordingly
        questions_train = [train_questions[i] for i in range(len(train_questions))
                          if i < len(X_train)]
        groups_train = self.create_enhanced_text_groups(questions_train)

        print(f"   Train: {len(X_train)} samples")
        print(f"   Validation: {len(X_val)} samples")

        # Test all classifiers
        all_results = []

        for name, classifier_info in self.classifiers.items():
            try:
                result = self.compare_single_classifier(
                    name, classifier_info, X_train, y_train, groups_train, X_val, y_val
                )
                if result:
                    all_results.append(result)
            except Exception as e:
                print(f"Error testing {name}: {str(e)}")
                continue

        # Sort results by validation balanced accuracy
        all_results.sort(key=lambda x: x['best_config']['val_balanced_accuracy'], reverse=True)

        # Print summary
        print("\n" + "=" * 80)
        print("COMPARISON RESULTS SUMMARY")
        print("=" * 80)

        print(f"{'Rank':<4} {'Classifier':<20} {'Scaler':<15} {'Val Bal Acc':<12} {'Val F1':<10} {'Time':<8}")
        print("-" * 80)

        for i, result in enumerate(all_results, 1):
            config = result['best_config']
            print(f"{i:<4} {result['name']:<20} {config['scaler']:<15} "
                  f"{config['val_balanced_accuracy']:<12.4f} "
                  f"{config['val_f1_macro']:<10.4f} "
                  f"{config['training_time']:<8.2f}s")

        # Test best classifier on test set
        if all_results:
            print(f"\n=== TESTING BEST CLASSIFIER ON TEST SET ===")
            best_result = all_results[0]
            best_classifier = best_result['best_config']['grid_search']

            # Load test data
            test_questions, test_categories = self.load_dataset(test_file)
            X_test = self.encode_with_normalization(test_questions)
            y_test = np.array([self.label2id[cat] for cat in test_categories])

            # Test performance
            test_accuracy = best_classifier.score(X_test, y_test)
            test_pred = best_classifier.predict(X_test)
            test_balanced_acc = balanced_accuracy_score(y_test, test_pred)
            test_f1_macro = f1_score(y_test, test_pred, average='macro')

            print(f"Best Classifier: {best_result['name']} with {best_result['best_config']['scaler']}")
            print(f"Test Accuracy: {test_accuracy:.4f}")
            print(f"Test Balanced Accuracy: {test_balanced_acc:.4f}")
            print(f"Test F1 Macro: {test_f1_macro:.4f}")

            # Compare with current baseline (LogisticRegression)
            baseline_result = next((r for r in all_results if r['name'] == 'LogisticRegression'), None)
            if baseline_result:
                baseline_acc = baseline_result['best_config']['val_balanced_accuracy']
                best_acc = best_result['best_config']['val_balanced_accuracy']
                improvement = ((best_acc - baseline_acc) / baseline_acc) * 100
                print(f"\nImprovement over LogisticRegression: {improvement:+.2f}%")

        # Save detailed results
        os.makedirs(output_dir, exist_ok=True)

        # Prepare results for JSON serialization
        serializable_results = []
        for result in all_results:
            config = result['best_config'].copy()
            # Remove grid_search object as it's not serializable
            config.pop('grid_search', None)
            serializable_results.append({
                'name': result['name'],
                'best_config': config,
                'ranking': len(serializable_results) + 1
            })

        comparison_summary = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'total_classifiers_tested': len(all_results),
            'best_classifier': {
                'name': all_results[0]['name'] if all_results else None,
                'scaler': all_results[0]['best_config']['scaler'] if all_results else None,
                'val_balanced_accuracy': all_results[0]['best_config']['val_balanced_accuracy'] if all_results else None
            },
            'detailed_results': serializable_results
        }

        with open(f"{output_dir}/classifier_comparison_summary.json", 'w', encoding='utf-8') as f:
            json.dump(comparison_summary, f, indent=2, ensure_ascii=False)

        print(f"\nDetailed results saved to {output_dir}/classifier_comparison_summary.json")

        return all_results

def main():
    """Main comparison function"""
    print("Bengali Land Service Classification - Classifier Comparison")
    print("=" * 70)

    # Check if datasets exist
    train_file = 'gemma_train.csv'
    test_file = 'gemma_test.csv'

    if not os.path.exists(train_file) or not os.path.exists(test_file):
        print("Training or test dataset not found.")
        return

    # Initialize comparison framework
    comparison = ClassifierComparison()

    # Run comprehensive comparison
    results = comparison.run_comprehensive_comparison(train_file, test_file)

    if results:
        print(f"\n🎯 Best classifier found: {results[0]['name']} with {results[0]['best_config']['scaler']}")
        print(f"🎯 Validation Balanced Accuracy: {results[0]['best_config']['val_balanced_accuracy']:.4f}")
    else:
        print("No classifiers completed successfully.")

if __name__ == "__main__":
    main()