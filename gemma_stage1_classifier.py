#!/usr/bin/env python3
"""
EmbeddingGemma Stage 1: 4-Category Classification
Uses google/embeddinggemma-300m for KHATIYAN, LDT, LSG, MUTATION classification
"""

import numpy as np
import csv
import json
import os
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pickle

class GemmaStage1Classifier:

    def __init__(self, model_name="google/embeddinggemma-300m"):
        """Initialize EmbeddingGemma for 4-category classification"""
        print(f"Loading EmbeddingGemma: {model_name}")

        # NO FALLBACK - only EmbeddingGemma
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

        self.classifier = None
        self.scaler = StandardScaler()

    def encode_for_classification(self, texts: List[str]) -> np.ndarray:
        """
        Encode texts using EmbeddingGemma classification prompt
        """
        # Use proper EmbeddingGemma classification prompt
        prompted_texts = [f"task: classification | query: {text}" for text in texts]

        embeddings = self.model.encode(
            prompted_texts,
            show_progress_bar=True,
            batch_size=32
        )

        return embeddings

    def load_dataset(self, filepath: str) -> Tuple[List[str], List[str]]:
        """Load question and category columns from a 2-column CSV file"""

        print(f"Loading training data: {filepath}")
        questions, categories = [], []

        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                questions.append(row['question'])
                categories.append(row['category'])

        print(f"   Training samples: {len(questions)}")

        from collections import Counter
        distribution = Counter(categories)
        print(f"   Training distribution: {dict(distribution)}")

        return questions, categories

    def train(self, train_file: str, output_dir: str = "./gemma_stage1_model"):
        """Train EmbeddingGemma 4-category classifier"""

        print("Training EmbeddingGemma Stage 1: 4-Category Classification")
        print("=" * 60)

        train_questions, train_categories = self.load_dataset(train_file)

        print("Generating EmbeddingGemma embeddings...")
        train_embeddings = self.encode_for_classification(train_questions)
        print(f"   Embedding dimension: {train_embeddings.shape[1]}")

        print("Scaling embeddings...")
        train_embeddings_scaled = self.scaler.fit_transform(train_embeddings)

        train_labels = [self.label2id[cat] for cat in train_categories]

        print("Training logistic regression...")
        self.classifier = LogisticRegression(
            max_iter=2000,
            random_state=42,
            class_weight='balanced',
            C=1.0
        )

        self.classifier.fit(train_embeddings_scaled, train_labels)

        self.save_model(output_dir)

        print(f"\nEmbeddingGemma Stage 1 model saved to {output_dir}")
        return self.classifier

    def predict(self, text: str, return_confidence: bool = False):
        """Predict category for input text"""
        if self.classifier is None:
            raise ValueError("Model not trained")

        # Generate embedding
        embedding = self.encode_for_classification([text])
        embedding_scaled = self.scaler.transform(embedding)

        # Predict
        prediction = self.classifier.predict(embedding_scaled)[0]
        predicted_category = self.id2label[int(prediction)]

        if return_confidence:
            probabilities = self.classifier.predict_proba(embedding_scaled)[0]
            confidence_scores = {self.id2label[i]: float(prob) for i, prob in enumerate(probabilities)}
            return predicted_category, confidence_scores

        return predicted_category

    def save_model(self, output_dir: str):
        """Save trained model"""
        os.makedirs(output_dir, exist_ok=True)

        # Save components
        with open(f"{output_dir}/classifier.pkl", 'wb') as f:
            pickle.dump(self.classifier, f)

        with open(f"{output_dir}/scaler.pkl", 'wb') as f:
            pickle.dump(self.scaler, f)

        # Save config
        config = {
            'model_type': 'embeddinggemma_stage1',
            'embedding_model': 'google/embeddinggemma-300m',
            'num_labels': 4,
            'label2id': self.label2id,
            'id2label': self.id2label
        }

        with open(f"{output_dir}/config.json", 'w') as f:
            json.dump(config, f, indent=2)

        print(f"Model saved to {output_dir}")

    def load_model(self, model_dir: str):
        """Load trained model"""
        with open(f"{model_dir}/classifier.pkl", 'rb') as f:
            self.classifier = pickle.load(f)

        with open(f"{model_dir}/scaler.pkl", 'rb') as f:
            self.scaler = pickle.load(f)

        print(f"Model loaded from {model_dir}")

def main():
    """Main training function"""
    print("EmbeddingGemma Stage 1: 4-Category Classification")
    print("=" * 55)
    print("Model: google/embeddinggemma-300m")
    print()

    # Check if transformed datasets exist
    train_file = 'gemma_train.csv'
    if not os.path.exists(train_file):
        print("Training dataset not found.")
        return

    # Train classifier
    classifier = GemmaStage1Classifier()
    classifier.train(train_file)

if __name__ == "__main__":
    main()
