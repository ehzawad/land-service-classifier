#!/usr/bin/env python3
"""
EmbeddingGemma Classifier for Bengali Land Services
Pipeline: EmbeddingGemma -> StandardScaler -> LogisticRegression -> Sigmoid Calibration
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
from sklearn.metrics import make_scorer, balanced_accuracy_score
import joblib
from tempfile import mkdtemp
import warnings
warnings.filterwarnings('ignore')

class GemmaClassifier:
    """Bengali Land Service Classifier"""

    def __init__(self, model_name="google/embeddinggemma-300m", cache_dir=None):
        """Initialize classifier"""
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

        # Cache directory
        self.cache_dir = cache_dir or mkdtemp()

        # Category names
        self.category_full_names = {
            "KHATIYAN": "Khatian Services",
            "LDT": "Land Development Tax",
            "LSG": "Land Services Gateway",
            "MUTATION": "Mutation (Name Transfer)"
        }

        # Bengali stop words
        self.bengali_stops = {
            'কি', 'কী', 'এর', 'একটি', 'হয়', 'করা', 'করে',
            'থেকে', 'এবং', 'বা', 'যে', 'যা', 'সেই', 'এই'
        }

    def enhanced_normalize_text(self, text: str) -> str:
        """Enhanced Bengali text normalization"""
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
        """Enhanced grouping with Bengali text normalization"""
        groups = []
        for text in texts:
            normalized = self.enhanced_normalize_text(text)
            text_hash = hashlib.md5(normalized.encode('utf-8')).hexdigest()
            groups.append(text_hash)

        # Convert to integer group IDs
        unique_groups = list(set(groups))
        group_to_id = {group: i for i, group in enumerate(unique_groups)}
        group_ids = np.array([group_to_id[group] for group in groups])

        print(f"Enhanced grouping: {len(unique_groups)} unique groups from {len(texts)} samples")
        return group_ids

    def encode_with_normalization(self, texts: List[str]) -> np.ndarray:
        """Encode with classification task prompt"""
        prompted_texts = [f"task: classification | query: {text}" for text in texts]

        embeddings = self.model.encode(
            prompted_texts,
            show_progress_bar=True,
            batch_size=32,
            normalize_embeddings=True
        )

        return embeddings

    def create_pipeline(self) -> Pipeline:
        """Create the ML pipeline"""
        pipeline = Pipeline([
            ("scale", StandardScaler()),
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
        """Load dataset"""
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

    def train_with_validation_split(self, train_file: str, output_dir: str = "./gemma_model"):
        """Train with proper train/validation split"""
        print("Training EmbeddingGemma Classifier")
        print("=" * 65)

        # Load training data
        train_questions, train_categories = self.load_dataset(train_file)

        # Generate embeddings
        print("Generating embeddings with normalization...")
        X_full = self.encode_with_normalization(train_questions)
        print(f"   Embedding dimension: {X_full.shape[1]}")

        # Convert labels
        y_full = np.array([self.label2id[cat] for cat in train_categories])

        # Create enhanced groups
        print("Creating enhanced text groups...")
        groups_full = self.create_enhanced_text_groups(train_questions)

        # Train/validation split
        print("Creating stratified train/validation split...")
        indices = np.arange(len(X_full))
        X_train, X_val, y_train, y_val, train_indices, val_indices = train_test_split(
            X_full, y_full, indices,
            test_size=0.2,
            stratify=y_full,
            random_state=42
        )

        groups_train = groups_full[train_indices]
        groups_val = groups_full[val_indices]

        print(f"   Train: {len(X_train)} samples")
        print(f"   Validation: {len(X_val)} samples")

        # Create pipeline
        self.pipeline = self.create_pipeline()

        # Parameter grid
        param_grid = {
            "scale": [StandardScaler(), Normalizer(norm="l2")],
            "clf__C": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
            "clf__class_weight": ['balanced', None]
        }

        # Cross-validation with groups
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

        # Grid search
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

        # Fit grid search
        self.grid_search.fit(X_train, y_train, groups=groups_train)

        # Get best pipeline
        best_pipeline = self.grid_search.best_estimator_

        print(f"\nBest parameters: {self.grid_search.best_params_}")
        print(f"Best CV balanced accuracy: {self.grid_search.best_score_:.4f}")

        # Validate
        val_score = best_pipeline.score(X_val, y_val)
        print(f"Validation accuracy: {val_score:.4f}")

        # Sigmoid calibration
        print(f"Applying sigmoid calibration (CV=5)...")
        self.calibrated_pipeline = CalibratedClassifierCV(
            best_pipeline,
            method='sigmoid',
            cv=5,
            ensemble=True
        )

        # Fit on full training set
        self.calibrated_pipeline.fit(X_full, y_full)

        # Save model
        self.save_model(output_dir)

        print(f"\nModel saved to {output_dir}")
        return self.calibrated_pipeline

    def predict(self, text: str, return_confidence: bool = False):
        """Predict category"""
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
        """Save the model"""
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
            'model_type': 'embeddinggemma_classifier',
            'embedding_model': 'google/embeddinggemma-300m',
            'num_labels': 4,
            'label2id': self.label2id,
            'id2label': self.id2label,
            'category_full_names': self.category_full_names,
            'best_params': best_params,
            'best_cv_score': float(self.grid_search.best_score_) if self.grid_search else None,
            'pipeline': 'EmbeddingGemma -> StandardScaler -> LogisticRegression -> Sigmoid Calibration'
        }

        with open(f"{output_dir}/config.json", 'w') as f:
            json.dump(config, f, indent=2)

        print(f"Model saved to {output_dir}")

    def load_model(self, model_dir: str):
        """Load model"""
        self.calibrated_pipeline = joblib.load(f"{model_dir}/final_calibrated_pipeline.pkl")

        if os.path.exists(f"{model_dir}/final_grid_search.pkl"):
            self.grid_search = joblib.load(f"{model_dir}/final_grid_search.pkl")

        with open(f"{model_dir}/config.json", 'r') as f:
            config = json.load(f)
            if 'category_full_names' in config:
                self.category_full_names = config['category_full_names']

        print(f"Model loaded from {model_dir}")

def main():
    """Main training function"""
    print("EmbeddingGemma Classifier")
    print("=" * 45)
    print("Pipeline: EmbeddingGemma -> StandardScaler -> LogisticRegression -> Sigmoid Calibration")
    print()

    # Check datasets
    train_file = 'mol_train_dataset.csv'
    test_file = 'mol_test_dataset.csv'

    if not os.path.exists(train_file):
        print(f"Training dataset not found: {train_file}")
        return

    # Initialize classifier
    classifier = GemmaClassifier()

    # Train
    output_dir = "./gemma_model"
    classifier.train_with_validation_split(train_file, output_dir)

    print(f"\nTraining complete. Model saved to {output_dir}/")
    print(f"Run evaluation script to test the model.")

if __name__ == "__main__":
    main()