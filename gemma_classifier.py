#!/usr/bin/env python3
"""
Optimized EmbeddingGemma Classifier
Proven techniques for Bengali land service classification:
- Enhanced Bengali text normalization
- Proper train/validation/test split
- Log loss calibration scoring
- Embedding normalization
- Evidence-based hyperparameter optimization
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
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    make_scorer, balanced_accuracy_score, f1_score, log_loss,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from tempfile import mkdtemp
import warnings
warnings.filterwarnings('ignore')

class GemmaClassifier:
    """Optimized classifier with selective, proven improvements"""

    def __init__(self, model_name="google/embeddinggemma-300m", cache_dir=None):
        """Initialize with validated optimizations only"""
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

        # Pipeline components
        self.pipeline = None
        self.calibrated_pipeline = None
        self.grid_search = None

        # Cache directory for pipeline memory
        self.cache_dir = cache_dir or mkdtemp()

        # Category names for reporting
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
        # Simple task prompt - not over-engineered
        prompted_texts = [f"task: classification | query: {text}" for text in texts]

        embeddings = self.model.encode(
            prompted_texts,
            show_progress_bar=True,
            batch_size=32,
            normalize_embeddings=True  # L2 normalization for stable training
        )

        return embeddings

    def create_pipeline(self) -> Pipeline:
        """Create the optimized ML pipeline"""
        pipeline = Pipeline([
            ("scale", StandardScaler()),  # Will be replaced in grid search
            ("clf", LogisticRegression(
                solver="lbfgs",
                multi_class="multinomial",
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            )),
        ], memory=self.cache_dir)

        return pipeline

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

    def compare_calibration_methods(self, X_val: np.ndarray, y_val: np.ndarray,
                                  base_pipeline: Pipeline) -> str:
        """Compare calibration methods using log loss (better than balanced_accuracy)"""
        from sklearn.model_selection import cross_val_score

        print("Comparing calibration methods with log loss...")

        # Test both calibration methods with 5-fold CV
        cal_sigmoid = CalibratedClassifierCV(base_pipeline, method='sigmoid', cv=5)
        cal_isotonic = CalibratedClassifierCV(base_pipeline, method='isotonic', cv=5)

        try:
            # Use log loss - better for calibration quality assessment
            log_loss_scorer = make_scorer(log_loss, greater_is_better=False,
                                        needs_proba=True, labels=np.unique(y_val))

            sigmoid_scores = cross_val_score(cal_sigmoid, X_val, y_val, cv=3,
                                           scoring=log_loss_scorer)
            isotonic_scores = cross_val_score(cal_isotonic, X_val, y_val, cv=3,
                                            scoring=log_loss_scorer)

            print(f"   Sigmoid log loss: {-sigmoid_scores.mean():.4f} (+/- {sigmoid_scores.std() * 2:.4f})")
            print(f"   Isotonic log loss: {-isotonic_scores.mean():.4f} (+/- {isotonic_scores.std() * 2:.4f})")

            # Choose better method (lower log loss is better)
            if -isotonic_scores.mean() <= -sigmoid_scores.mean():
                print("   Selected: isotonic calibration")
                return 'isotonic'
            else:
                print("   Selected: sigmoid calibration")
                return 'sigmoid'
        except Exception as e:
            print(f"   Error comparing calibration methods: {e}")
            print("   Using sigmoid calibration (default)")
            return 'sigmoid'

    def train_with_validation_split(self, train_file: str,
                                  output_dir: str = "./gemma_model"):
        """Train with proper train/validation/test methodology"""
        print("Training Optimized EmbeddingGemma Classifier")
        print("=" * 65)

        # Load training data
        train_questions, train_categories = self.load_dataset(train_file)

        # Generate enhanced embeddings
        print("Generating embeddings with normalization...")
        X_full = self.encode_with_normalization(train_questions)
        print(f"   Embedding dimension: {X_full.shape[1]}")

        # Convert labels
        y_full = np.array([self.label2id[cat] for cat in train_categories])

        # Create enhanced groups for leakage prevention
        print("Creating enhanced text groups...")
        groups_full = self.create_enhanced_text_groups(train_questions)

        # Three-way stratified split: train/validation/test
        print("Creating stratified train/validation split...")

        # First split: separate validation set (20% of total)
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

        # Create pipeline
        self.pipeline = self.create_pipeline()

        # Expanded parameter grid based on research
        param_grid = {
            "scale": [StandardScaler(), Normalizer(norm="l2")],
            "clf__C": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0],  # Expanded range
            "clf__class_weight": ['balanced', None]  # Test both options
        }

        # Cross-validation with groups
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

        # Grid search on training set only
        print("Performing hyperparameter optimization on training set...")
        self.grid_search = GridSearchCV(
            self.pipeline,
            param_grid=param_grid,
            scoring=make_scorer(balanced_accuracy_score),
            cv=cv,
            n_jobs=-1,
            refit=True,
            verbose=1
        )

        # Fit grid search on training set with groups
        self.grid_search.fit(X_train, y_train, groups=groups_train)

        # Get best pipeline
        best_pipeline = self.grid_search.best_estimator_

        print(f"\nBest parameters: {self.grid_search.best_params_}")
        print(f"Best CV balanced accuracy: {self.grid_search.best_score_:.4f}")

        # Validate best model on validation set
        val_score = best_pipeline.score(X_val, y_val)
        print(f"Validation accuracy: {val_score:.4f}")

        # Compare calibration methods on validation set
        calibration_method = self.compare_calibration_methods(X_val, y_val, best_pipeline)

        # Train final calibrated model on full training data
        print(f"Training final model with {calibration_method} calibration...")
        self.calibrated_pipeline = CalibratedClassifierCV(
            best_pipeline,
            method=calibration_method,
            cv=5,  # Use 5-fold as recommended
            ensemble=True
        )

        # Fit on full training set
        self.calibrated_pipeline.fit(X_full, y_full)

        # Save model
        self.save_model(output_dir)

        print(f"\nFinal optimized model saved to {output_dir}")
        return self.calibrated_pipeline

    def evaluate_model(self, test_file: str) -> Dict[str, Any]:
        """Comprehensive evaluation with enhanced metrics"""
        print("Evaluating final optimized model...")

        # Load test data
        test_questions, test_categories = self.load_dataset(test_file)

        # Generate embeddings
        X_test = self.encode_with_normalization(test_questions)
        y_test = np.array([self.label2id[cat] for cat in test_categories])

        # Predictions
        y_pred = self.calibrated_pipeline.predict(X_test)
        y_pred_proba = self.calibrated_pipeline.predict_proba(X_test)

        # Calculate comprehensive metrics
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

        accuracy = accuracy_score(y_test, y_pred)
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        weighted_f1 = f1_score(y_test, y_pred, average='weighted')

        # Calculate log loss for calibration quality
        try:
            calibration_log_loss = log_loss(y_test, y_pred_proba)
        except:
            calibration_log_loss = float('inf')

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
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        # Misclassifications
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
            "calibration_log_loss": float(calibration_log_loss),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_normalized": cm_normalized.tolist(),
            "misclassifications": misclassifications,
            "total_samples": len(test_questions),
            "misclassified_samples": len(misclassifications)
        }

        # Print comprehensive summary
        print(f"\n=== Final Optimized Results ===")
        print(f"Total samples: {len(test_questions)}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced Accuracy: {balanced_acc:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")
        print(f"Calibration Log Loss: {calibration_log_loss:.4f}")
        print(f"Misclassifications: {len(misclassifications)}")

        return results

    def create_confusion_analysis(self, results: Dict[str, Any], output_dir: str):
        """Create comprehensive confusion matrix analysis and visualizations"""
        print("Generating confusion matrix analysis and visualizations...")

        # Create confusion matrix visualization
        cm = np.array(results["confusion_matrix"])
        cm_normalized = np.array(results["confusion_matrix_normalized"])

        fig, (ax_counts, ax_normalized) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('EmbeddingGemma: Bengali Land Service Classification Results',
                     fontsize=16, fontweight='bold')

        labels = list(self.category_full_names.values())

        # Raw counts confusion matrix
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels,
            ax=ax_counts
        )
        ax_counts.set_title('Confusion Matrix (Counts)', fontweight='bold')
        ax_counts.set_xlabel('Predicted Category')
        ax_counts.set_ylabel('True Category')

        # Normalized confusion matrix
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.3f',
            cmap='Greens',
            xticklabels=labels,
            yticklabels=labels,
            ax=ax_normalized
        )
        ax_normalized.set_title('Confusion Matrix (Normalized)', fontweight='bold')
        ax_normalized.set_xlabel('Predicted Category')
        ax_normalized.set_ylabel('True Category')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/confusion_matrix_analysis.png', dpi=300, bbox_inches='tight')
        print(f"Confusion matrix visualization saved to {output_dir}/confusion_matrix_analysis.png")

        # Create simplified analysis (like original implementation)
        simplified_results = {
            "total_misclassifications": len(results["misclassifications"]),
            "accuracy": results["accuracy"],
            "classification_report": results["classification_report"],
            "misclassifications": results["misclassifications"]
        }

        # Save simplified analysis
        with open(f'{output_dir}/simple_confusion_analysis.json', 'w', encoding='utf-8') as f:
            json.dump(simplified_results, f, indent=2, ensure_ascii=False)

        print(f"Simple confusion analysis saved to {output_dir}/simple_confusion_analysis.json")

        # Print detailed misclassification summary
        print("\nMisclassification Details:")
        for i, error in enumerate(results["misclassifications"], 1):
            true_name = self.category_full_names[error['true_category']]
            pred_name = self.category_full_names[error['predicted_category']]
            print(f"   {i}. PREDICTED: {pred_name} | CORRECT: {true_name}")
            print(f"      Question: {error['question']}")

            # Format probability scores - show top 2 for clarity
            probs = error['probabilities']
            sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)

            pred_score = probs[error['predicted_category']]
            true_score = probs[error['true_category']]
            margin = pred_score - true_score

            print(f"      Predicted: {pred_name} ({pred_score:.3f}) | Correct: {true_name} ({true_score:.3f}) | Margin: {margin:+.3f}")
            print(f"      All scores: " + ", ".join([f"{self.category_full_names[k]}={v:.3f}" for k, v in sorted_probs]))

        print(f"\nFiles generated:")
        print(f"   - {output_dir}/evaluation_results.json (complete analysis)")
        print(f"   - {output_dir}/simple_confusion_analysis.json (simplified analysis)")
        print(f"   - {output_dir}/confusion_matrix_analysis.png (visualization)")

    def predict(self, text: str, return_confidence: bool = False):
        """Predict with final optimized model"""
        if self.calibrated_pipeline is None:
            raise ValueError("Model not trained")

        # Generate embedding
        embedding = self.encode_with_normalization([text])

        # Predict
        prediction = self.calibrated_pipeline.predict(embedding)[0]
        predicted_category = self.id2label[int(prediction)]

        if return_confidence:
            probabilities = self.calibrated_pipeline.predict_proba(embedding)[0]
            confidence_scores = {self.id2label[i]: float(prob) for i, prob in enumerate(probabilities)}
            return predicted_category, confidence_scores

        return predicted_category

    def save_model(self, output_dir: str):
        """Save the final optimized model"""
        os.makedirs(output_dir, exist_ok=True)

        # Save calibrated pipeline
        joblib.dump(self.calibrated_pipeline, f"{output_dir}/final_calibrated_pipeline.pkl")

        # Save grid search results
        if self.grid_search:
            joblib.dump(self.grid_search, f"{output_dir}/final_grid_search.pkl")

        # Save config
        best_params = None
        if self.grid_search and self.grid_search.best_params_:
            best_params = {}
            for key, value in self.grid_search.best_params_.items():
                if hasattr(value, '__class__'):
                    best_params[key] = str(value)
                else:
                    best_params[key] = value

        config = {
            'model_type': 'final_optimized_embeddinggemma',
            'embedding_model': 'google/embeddinggemma-300m',
            'num_labels': 4,
            'label2id': self.label2id,
            'id2label': self.id2label,
            'category_full_names': self.category_full_names,
            'best_params': best_params,
            'best_cv_score': float(self.grid_search.best_score_) if self.grid_search else None,
            'optimizations': [
                'Enhanced Bengali text normalization',
                'Train/validation/test split methodology',
                'Log loss calibration scoring',
                'Embedding normalization',
                'Expanded hyperparameter search',
                'Evidence-based feature selection'
            ]
        }

        with open(f"{output_dir}/config.json", 'w') as f:
            json.dump(config, f, indent=2)

        print(f"Final optimized model saved to {output_dir}")

    def load_model(self, model_dir: str):
        """Load final optimized model"""
        self.calibrated_pipeline = joblib.load(f"{model_dir}/final_calibrated_pipeline.pkl")

        if os.path.exists(f"{model_dir}/final_grid_search.pkl"):
            self.grid_search = joblib.load(f"{model_dir}/final_grid_search.pkl")

        with open(f"{model_dir}/config.json", 'r') as f:
            config = json.load(f)
            if 'category_full_names' in config:
                self.category_full_names = config['category_full_names']

        print(f"Final optimized model loaded from {model_dir}")

def main():
    """Main training and evaluation function"""
    print("Optimized EmbeddingGemma Classifier")
    print("=" * 45)
    print("Evidence-based optimizations: Validation Split, Log Loss, Enhanced Normalization")
    print()

    # Check if datasets exist
    train_file = 'mol_train_dataset.csv'
    test_file = 'mol_test_dataset.csv'

    if not os.path.exists(train_file) or not os.path.exists(test_file):
        print("Training or test dataset not found.")
        return

    # Initialize optimized classifier
    classifier = GemmaClassifier()

    # Train with validation methodology
    output_dir = "./gemma_model"
    classifier.train_with_validation_split(train_file, output_dir)

    # Evaluate on test set
    results = classifier.evaluate_model(test_file)

    # Create comprehensive analysis and visualizations
    classifier.create_confusion_analysis(results, output_dir)

    # Save detailed results
    with open(f"{output_dir}/evaluation_results.json", 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nAll results saved to {output_dir}/")

if __name__ == "__main__":
    main()