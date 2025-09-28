#!/usr/bin/env python3
"""
Improved EmbeddingGemma Stage 1: 4-Category Classification
Features:
- Leakage-proof CV with StratifiedGroupKFold
- Pipeline approach with StandardScaler/Normalizer options
- Modern multinomial logistic regression
- Probability calibration
- Enhanced evaluation metrics
- Proper caching and persistence
"""

import numpy as np
import pandas as pd
import csv
import json
import os
import hashlib
import unicodedata
import re
from typing import List, Tuple, Dict, Any
from sentence_transformers import SentenceTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    make_scorer, balanced_accuracy_score, f1_score,
    confusion_matrix, classification_report, brier_score_loss
)
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import joblib
from tempfile import mkdtemp
import warnings
warnings.filterwarnings('ignore')

class ImprovedGemmaClassifier:
    """Improved EmbeddingGemma classifier with robust ML practices"""

    def __init__(self, model_name="google/embeddinggemma-300m", cache_dir=None):
        """Initialize EmbeddingGemma for 4-category classification"""
        print(f"Loading EmbeddingGemma: {model_name}")

        self.model = SentenceTransformer(model_name)
        print("EmbeddingGemma loaded successfully.")

        # Only 4 categories
        self.label2id = {
            'KHATIYAN': 0,
            'LDT': 1,
            'LSG': 2,
            'MUTATION': 3
        }
        self.id2label = {0: 'KHATIYAN', 1: 'LDT', 2: 'LSG', 3: 'MUTATION'}

        # Pipeline components
        self.pipeline = None
        self.calibrated_pipeline = None
        self.grid_search = None

        # Cache directory for pipeline memory
        self.cache_dir = cache_dir or mkdtemp()

        # Full category names for reporting
        self.category_full_names = {
            "KHATIYAN": "Khatian Services",
            "LDT": "Land Development Tax",
            "LSG": "Land Services Gateway",
            "MUTATION": "Mutation (Name Transfer)"
        }

    def normalize_text_for_grouping(self, text: str) -> str:
        """
        Normalize text to create groups for preventing leakage.
        Uses NFC normalization + collapsed whitespace + lowercasing.
        """
        # Unicode normalization (NFC)
        normalized = unicodedata.normalize('NFC', text)

        # Convert to lowercase
        normalized = normalized.lower()

        # Collapse multiple whitespace to single space
        normalized = re.sub(r'\s+', ' ', normalized)

        # Strip leading/trailing whitespace
        normalized = normalized.strip()

        return normalized

    def create_text_groups(self, texts: List[str]) -> np.ndarray:
        """
        Create groups based on normalized text hash to prevent leakage.
        Similar texts will have the same group ID.
        """
        groups = []
        for text in texts:
            normalized = self.normalize_text_for_grouping(text)
            # Create hash of normalized text
            text_hash = hashlib.md5(normalized.encode('utf-8')).hexdigest()
            groups.append(text_hash)

        # Convert to integer group IDs
        unique_groups = list(set(groups))
        group_to_id = {group: i for i, group in enumerate(unique_groups)}
        group_ids = np.array([group_to_id[group] for group in groups])

        print(f"Created {len(unique_groups)} unique text groups from {len(texts)} samples")
        return group_ids

    def encode_for_classification(self, texts: List[str]) -> np.ndarray:
        """Encode texts using EmbeddingGemma classification prompt"""
        prompted_texts = [f"task: classification | query: {text}" for text in texts]

        embeddings = self.model.encode(
            prompted_texts,
            show_progress_bar=True,
            batch_size=32
        )

        return embeddings

    def load_dataset(self, filepath: str) -> Tuple[List[str], List[str]]:
        """Load question and category columns from CSV file"""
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

    def create_pipeline(self) -> Pipeline:
        """Create the ML pipeline with preprocessing and classification"""
        pipeline = Pipeline([
            ("scale", StandardScaler()),  # Will be replaced in grid search
            ("clf", LogisticRegression(
                solver="lbfgs",
                multi_class="multinomial",
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            )),
        ], memory=self.cache_dir)  # Enable caching

        return pipeline

    def train_with_cv(self, train_file: str, output_dir: str = "./improved_gemma_model"):
        """Train with proper cross-validation and hyperparameter tuning"""
        print("Training Improved EmbeddingGemma Classifier")
        print("=" * 60)

        # Load data
        train_questions, train_categories = self.load_dataset(train_file)

        # Generate embeddings
        print("Generating EmbeddingGemma embeddings...")
        X = self.encode_for_classification(train_questions)
        print(f"   Embedding dimension: {X.shape[1]}")

        # Convert labels
        y = np.array([self.label2id[cat] for cat in train_categories])

        # Create groups for leakage prevention
        print("Creating text groups for leakage-proof CV...")
        groups = self.create_text_groups(train_questions)

        # Create pipeline
        self.pipeline = self.create_pipeline()

        # Parameter grid for geometry tuning
        param_grid = {
            "scale": [StandardScaler(), Normalizer(norm="l2")],
            "clf__C": [0.25, 0.5, 1.0, 2.0, 4.0],
        }

        # Cross-validation with group awareness
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

        # Grid search with balanced accuracy scoring
        print("Performing grid search with leakage-proof CV...")
        self.grid_search = GridSearchCV(
            self.pipeline,
            param_grid=param_grid,
            scoring=make_scorer(balanced_accuracy_score),
            cv=cv,
            n_jobs=-1,
            refit=True,
            verbose=1
        )

        # Fit grid search
        self.grid_search.fit(X, y, groups=groups)

        # Get best pipeline
        best_pipeline = self.grid_search.best_estimator_

        print(f"\nBest parameters: {self.grid_search.best_params_}")
        print(f"Best CV score (balanced accuracy): {self.grid_search.best_score_:.4f}")

        # Compare and select calibration method
        calibration_method = self._compare_calibration_methods(X, y, best_pipeline)

        # Probability calibration with selected method
        print(f"Calibrating probabilities using {calibration_method} method...")
        self.calibrated_pipeline = CalibratedClassifierCV(
            best_pipeline,
            method=calibration_method,
            cv=3,
            ensemble=True
        )

        # Fit calibrated model
        self.calibrated_pipeline.fit(X, y)

        # Save model
        self.save_model(output_dir)

        print(f"\nImproved model saved to {output_dir}")
        return self.calibrated_pipeline

    def _compare_calibration_methods(self, X: np.ndarray, y: np.ndarray, base_pipeline: Pipeline) -> str:
        """Compare sigmoid vs isotonic calibration using balanced accuracy"""
        from sklearn.model_selection import cross_val_score

        print("Comparing calibration methods...")

        # Test both calibration methods
        cal_sigmoid = CalibratedClassifierCV(base_pipeline, method='sigmoid', cv=3)
        cal_isotonic = CalibratedClassifierCV(base_pipeline, method='isotonic', cv=3)

        try:
            # Use balanced accuracy for comparison
            sigmoid_scores = cross_val_score(cal_sigmoid, X, y, cv=3,
                                           scoring=make_scorer(balanced_accuracy_score))
            isotonic_scores = cross_val_score(cal_isotonic, X, y, cv=3,
                                            scoring=make_scorer(balanced_accuracy_score))

            print(f"   Sigmoid balanced accuracy: {sigmoid_scores.mean():.4f} (+/- {sigmoid_scores.std() * 2:.4f})")
            print(f"   Isotonic balanced accuracy: {isotonic_scores.mean():.4f} (+/- {isotonic_scores.std() * 2:.4f})")

            # Choose better method (higher balanced accuracy is better)
            if isotonic_scores.mean() >= sigmoid_scores.mean():
                print("   Selected: isotonic calibration")
                return 'isotonic'
            else:
                print("   Selected: sigmoid calibration")
                return 'sigmoid'
        except Exception as e:
            print(f"   Error comparing calibration methods: {e}")
            print("   Using isotonic calibration (default)")
            return 'isotonic'

    def evaluate_model(self, test_file: str) -> Dict[str, Any]:
        """Comprehensive evaluation with enhanced metrics"""
        print("Evaluating model with enhanced metrics...")

        # Load test data
        test_questions, test_categories = self.load_dataset(test_file)

        # Generate embeddings
        X_test = self.encode_for_classification(test_questions)
        y_test = np.array([self.label2id[cat] for cat in test_categories])

        # Predictions
        y_pred = self.calibrated_pipeline.predict(X_test)
        y_pred_proba = self.calibrated_pipeline.predict_proba(X_test)

        # Calculate enhanced metrics
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

        accuracy = accuracy_score(y_test, y_pred)
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        weighted_f1 = f1_score(y_test, y_pred, average='weighted')

        # Classification report
        report = classification_report(
            y_test, y_pred,
            labels=list(self.id2label.keys()),
            target_names=list(self.category_full_names.values()),
            output_dict=True,
            zero_division=0
        )

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=list(self.id2label.keys()))

        # Normalized confusion matrix (recall per class)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        # Find misclassifications
        misclassifications = []
        for i, (question, true_cat, pred_cat) in enumerate(zip(test_questions, test_categories,
                                                              [self.id2label[p] for p in y_pred])):
            if true_cat != pred_cat:
                proba_dict = {self.id2label[j]: float(y_pred_proba[i][j])
                             for j in range(len(self.id2label))}

                misclassifications.append({
                    "question": question,
                    "true_category": true_cat,
                    "predicted_category": pred_cat,
                    "probabilities": proba_dict
                })

        results = {
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_acc),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_normalized": cm_normalized.tolist(),
            "misclassifications": misclassifications,
            "total_samples": len(test_questions),
            "misclassified_samples": len(misclassifications)
        }

        # Print summary
        print(f"\n=== Enhanced Evaluation Results ===")
        print(f"Total samples: {len(test_questions)}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced Accuracy: {balanced_acc:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")
        print(f"Misclassifications: {len(misclassifications)}")

        return results

    def create_enhanced_visualizations(self, results: Dict[str, Any], output_dir: str):
        """Create enhanced confusion matrix and calibration plots"""

        # Confusion matrix visualization
        cm = np.array(results["confusion_matrix"])
        cm_normalized = np.array(results["confusion_matrix_normalized"])

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Enhanced EmbeddingGemma Classification Analysis', fontsize=16, fontweight='bold')

        # Raw counts
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=list(self.category_full_names.values()),
            yticklabels=list(self.category_full_names.values()),
            ax=ax1
        )
        ax1.set_title('Confusion Matrix (Counts)')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('True')

        # Normalized (recall per class)
        sns.heatmap(
            cm_normalized, annot=True, fmt='.3f', cmap='Greens',
            xticklabels=list(self.category_full_names.values()),
            yticklabels=list(self.category_full_names.values()),
            ax=ax2
        )
        ax2.set_title('Confusion Matrix (Normalized - Recall)')
        ax2.set_xlabel('Predicted')
        ax2.set_ylabel('True')

        # Per-class metrics
        report = results["classification_report"]
        classes = list(self.category_full_names.values())
        precision = [report[cls]["precision"] for cls in classes]
        recall = [report[cls]["recall"] for cls in classes]
        f1 = [report[cls]["f1-score"] for cls in classes]

        x = np.arange(len(classes))
        width = 0.25

        ax3.bar(x - width, precision, width, label='Precision', alpha=0.8)
        ax3.bar(x, recall, width, label='Recall', alpha=0.8)
        ax3.bar(x + width, f1, width, label='F1-Score', alpha=0.8)

        ax3.set_xlabel('Classes')
        ax3.set_ylabel('Score')
        ax3.set_title('Per-Class Metrics')
        ax3.set_xticks(x)
        ax3.set_xticklabels(classes, rotation=45, ha='right')
        ax3.legend()
        ax3.set_ylim(0, 1)

        # Overall metrics comparison
        metrics = ['Accuracy', 'Balanced Accuracy', 'Macro F1', 'Weighted F1']
        values = [results['accuracy'], results['balanced_accuracy'],
                 results['macro_f1'], results['weighted_f1']]

        bars = ax4.bar(metrics, values, color=['skyblue', 'lightgreen', 'lightcoral', 'lightsalmon'])
        ax4.set_ylabel('Score')
        ax4.set_title('Overall Metrics')
        ax4.set_ylim(0, 1)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')

        plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/enhanced_analysis.png', dpi=300, bbox_inches='tight')
        print(f"Enhanced visualizations saved to {output_dir}/enhanced_analysis.png")

    def predict(self, text: str, return_confidence: bool = False):
        """Predict category for input text with calibrated probabilities"""
        if self.calibrated_pipeline is None:
            raise ValueError("Model not trained")

        # Generate embedding
        embedding = self.encode_for_classification([text])

        # Predict
        prediction = self.calibrated_pipeline.predict(embedding)[0]
        predicted_category = self.id2label[int(prediction)]

        if return_confidence:
            probabilities = self.calibrated_pipeline.predict_proba(embedding)[0]
            confidence_scores = {self.id2label[i]: float(prob) for i, prob in enumerate(probabilities)}
            return predicted_category, confidence_scores

        return predicted_category

    def save_model(self, output_dir: str):
        """Save the complete trained model"""
        os.makedirs(output_dir, exist_ok=True)

        # Save calibrated pipeline
        joblib.dump(self.calibrated_pipeline, f"{output_dir}/calibrated_pipeline.pkl")

        # Save grid search results
        if self.grid_search:
            joblib.dump(self.grid_search, f"{output_dir}/grid_search.pkl")

        # Save config (convert non-serializable objects)
        best_params = None
        if self.grid_search and self.grid_search.best_params_:
            best_params = {}
            for key, value in self.grid_search.best_params_.items():
                if hasattr(value, '__class__'):
                    # Convert sklearn objects to string representation
                    best_params[key] = str(value)
                else:
                    best_params[key] = value

        config = {
            'model_type': 'improved_embeddinggemma_stage1',
            'embedding_model': 'google/embeddinggemma-300m',
            'num_labels': 4,
            'label2id': self.label2id,
            'id2label': self.id2label,
            'category_full_names': self.category_full_names,
            'best_params': best_params,
            'best_cv_score': float(self.grid_search.best_score_) if self.grid_search else None
        }

        with open(f"{output_dir}/config.json", 'w') as f:
            json.dump(config, f, indent=2)

        print(f"Model saved to {output_dir}")

    def load_model(self, model_dir: str):
        """Load trained model"""
        self.calibrated_pipeline = joblib.load(f"{model_dir}/calibrated_pipeline.pkl")

        if os.path.exists(f"{model_dir}/grid_search.pkl"):
            self.grid_search = joblib.load(f"{model_dir}/grid_search.pkl")

        with open(f"{model_dir}/config.json", 'r') as f:
            config = json.load(f)
            if 'category_full_names' in config:
                self.category_full_names = config['category_full_names']

        print(f"Model loaded from {model_dir}")

def main():
    """Main training and evaluation function"""
    print("Improved EmbeddingGemma Stage 1: 4-Category Classification")
    print("=" * 60)
    print("Features: Leakage-proof CV, Pipeline, Calibration, Enhanced Metrics")
    print()

    # Check if datasets exist
    train_file = 'gemma_train.csv'
    test_file = 'gemma_test.csv'

    if not os.path.exists(train_file) or not os.path.exists(test_file):
        print("Training or test dataset not found.")
        return

    # Initialize classifier
    classifier = ImprovedGemmaClassifier()

    # Train with improved pipeline
    output_dir = "./improved_gemma_model"
    classifier.train_with_cv(train_file, output_dir)

    # Evaluate on test set
    results = classifier.evaluate_model(test_file)

    # Create enhanced visualizations
    classifier.create_enhanced_visualizations(results, output_dir)

    # Save detailed results
    with open(f"{output_dir}/evaluation_results.json", 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nAll results saved to {output_dir}/")

if __name__ == "__main__":
    main()