#!/usr/bin/env python3
"""
Category-specific RAG System with EmbeddingGemma
Implements RAG-based semantic search for a single category
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging
import time
import torch
import faiss
import pickle
from sentence_transformers import SentenceTransformer

from config_rag import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CategoryRAG:
    """RAG system for a single category (KHATIYAN, LDT, LSG, or MUTATION)"""

    def __init__(self,
                 category: str,
                 model: Optional[SentenceTransformer] = None,
                 confidence_threshold: Optional[float] = None,
                 use_cache: bool = True):
        """
        Initialize category-specific RAG system

        Args:
            category: Category name (KHATIYAN, LDT, LSG, MUTATION)
            model: Shared SentenceTransformer model (optional, will create if None)
            confidence_threshold: Minimum confidence for predictions
            use_cache: Whether to use cached FAISS index
        """
        if category not in config.CATEGORIES:
            raise ValueError(f"Invalid category: {category}. Must be one of {list(config.CATEGORIES.keys())}")

        self.category = category
        self.confidence_threshold = confidence_threshold or config.DEFAULT_CONFIDENCE_THRESHOLDS[category]
        self.use_cache = use_cache

        logger.info(f"🚀 Initializing {category} RAG System...")

        # Use shared model or create new one
        if model is not None:
            self.model = model
            self.owns_model = False
        else:
            logger.info(f"🔧 Loading EmbeddingGemma model...")
            self.model = SentenceTransformer(
                config.MODEL_NAME,
                trust_remote_code=config.TRUST_REMOTE_CODE,
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )
            self.owns_model = True

        # Get file paths
        paths = config.get_category_paths(category)
        self.train_file = paths['train']
        self.test_file = paths['test']

        # Get cache paths
        cache_paths = config.get_cache_paths(category)
        self.index_path = cache_paths['index']
        self.metadata_path = cache_paths['metadata']

        # Data storage
        self.train_questions: List[str] = []
        self.train_tags: List[str] = []
        self.test_questions: List[str] = []
        self.test_tags: List[str] = []
        self.index: Optional[faiss.Index] = None

        # Initialize
        self._load_data()
        self._load_or_build_index()

        logger.info(f"✅ {category} RAG System ready! ({len(self.train_questions)} train, "
                   f"{len(self.test_questions)} test samples)")

    def _load_data(self):
        """Load training and test data for this category"""
        logger.info(f"📂 Loading {self.category} data...")

        # Load training data
        train_df = pd.read_csv(self.train_file)
        self.train_questions = train_df['question'].tolist()
        self.train_tags = train_df['tag'].tolist()

        # Load test data
        test_df = pd.read_csv(self.test_file)
        self.test_questions = test_df['question'].tolist()
        self.test_tags = test_df['tag'].tolist()

        logger.info(f"   Loaded {len(self.train_questions)} train, "
                   f"{len(self.test_questions)} test samples")

    def _load_or_build_index(self):
        """Load cached FAISS index or build new one"""
        if self.use_cache and self.index_path.exists() and self.metadata_path.exists():
            logger.info(f"📂 Loading cached FAISS index for {self.category}...")
            try:
                self.index = faiss.read_index(str(self.index_path))

                with open(self.metadata_path, 'rb') as f:
                    metadata = pickle.load(f)

                # Verify metadata
                if (metadata.get('category') == self.category and
                    metadata.get('num_samples') == len(self.train_questions)):

                    logger.info(f"   ✅ Loaded cached index: {self.index.ntotal} vectors")
                    return
                else:
                    logger.info("   ⚠️ Cache mismatch, rebuilding...")
            except Exception as e:
                logger.info(f"   ⚠️ Cache load failed: {e}, rebuilding...")

        # Build new index
        self._build_index()

        # Save index and metadata
        if self.use_cache:
            logger.info(f"💾 Saving FAISS index for {self.category}...")
            faiss.write_index(self.index, str(self.index_path))

            metadata = {
                'category': self.category,
                'embedding_dim': config.EMBEDDING_DIM,
                'num_samples': len(self.train_questions),
                'created_at': time.time()
            }

            with open(self.metadata_path, 'wb') as f:
                pickle.dump(metadata, f)

    def _build_index(self):
        """Build FAISS index from training questions with EmbeddingGemma prompts"""
        logger.info(f"🔨 Building FAISS index for {self.category}...")

        # Format training questions as documents with EmbeddingGemma prompts
        prompted_documents = [
            config.format_document_prompt(question, title=tag)
            for question, tag in zip(self.train_questions, self.train_tags)
        ]

        # Generate embeddings
        embeddings = self.model.encode(
            prompted_documents,
            batch_size=config.BATCH_SIZE,
            show_progress_bar=config.SHOW_PROGRESS_BAR,
            convert_to_numpy=config.CONVERT_TO_NUMPY,
            normalize_embeddings=config.NORMALIZE_EMBEDDINGS
        )

        # Build FAISS IndexFlatIP (inner product = cosine similarity for normalized)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings.astype('float32'))

        logger.info(f"   ✅ Built index: {self.index.ntotal} vectors, {embeddings.shape[1]}D")

    def classify(self, query: str, top_k: Optional[int] = None) -> Dict:
        """
        Classify query using RAG-based semantic search

        Args:
            query: Bengali text to classify
            top_k: Number of similar examples to retrieve

        Returns:
            Classification result with confidence and similar questions
        """
        if self.index is None:
            raise RuntimeError(f"{self.category} index not built")

        top_k = top_k or config.TOP_K_SIMILAR

        # Format query with EmbeddingGemma prompt
        prompted_query = config.format_query_prompt(query)

        # Generate query embedding
        query_embedding = self.model.encode(
            [prompted_query],
            convert_to_numpy=config.CONVERT_TO_NUMPY,
            normalize_embeddings=config.NORMALIZE_EMBEDDINGS
        )

        # Search similar questions in FAISS index
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)

        # Process results
        similar_questions = []
        for i in range(min(top_k, len(indices[0]))):
            idx = indices[0][i]
            similar_questions.append({
                'question': self.train_questions[idx],
                'tag': self.train_tags[idx],
                'similarity': float(scores[0][i])
            })

        # Primary prediction from most similar
        predicted_tag = similar_questions[0]['tag']
        confidence = similar_questions[0]['similarity']
        meets_threshold = confidence >= self.confidence_threshold

        return {
            'category': self.category,
            'query': query,
            'predicted_tag': predicted_tag,
            'confidence': confidence,
            'meets_threshold': meets_threshold,
            'similar_questions': similar_questions
        }

    def evaluate(self, use_test_set: bool = True) -> Dict:
        """
        Evaluate RAG system performance

        Args:
            use_test_set: If True, use test set; otherwise training set

        Returns:
            Evaluation metrics
        """
        if use_test_set:
            questions = self.test_questions
            true_tags = self.test_tags
            logger.info(f"🧪 Evaluating {self.category} on test set...")
        else:
            questions = self.train_questions
            true_tags = self.train_tags
            logger.warning(f"⚠️  Evaluating {self.category} on training set "
                          f"- expect inflated accuracy")

        predictions = []
        confidences = []
        top3_correct = 0
        top5_correct = 0

        for question, true_tag in zip(questions, true_tags):
            result = self.classify(question, top_k=5)
            predictions.append(result['predicted_tag'])
            confidences.append(result['confidence'])

            # Check top-K accuracy
            similar_tags = [q['tag'] for q in result['similar_questions']]
            if true_tag in similar_tags[:3]:
                top3_correct += 1
            if true_tag in similar_tags[:5]:
                top5_correct += 1

        # Calculate metrics
        from sklearn.metrics import accuracy_score
        accuracy = accuracy_score(true_tags, predictions)
        avg_confidence = np.mean(confidences)

        return {
            'category': self.category,
            'accuracy': accuracy,
            'top3_accuracy': top3_correct / len(questions),
            'top5_accuracy': top5_correct / len(questions),
            'average_confidence': avg_confidence,
            'total_samples': len(questions),
            'predictions': predictions,
            'true_labels': true_tags,
            'confidences': confidences
        }

    def get_stats(self) -> Dict:
        """Get system statistics"""
        return {
            'category': self.category,
            'model': config.MODEL_NAME,
            'faiss_index': config.INDEX_TYPE,
            'training_samples': len(self.train_questions),
            'test_samples': len(self.test_questions),
            'unique_tags': len(set(self.train_tags)),
            'embedding_dim': config.EMBEDDING_DIM,
            'confidence_threshold': self.confidence_threshold
        }


def main():
    """Demo of category-specific RAG"""
    print("🚀 Category-specific RAG Demo")
    print("=" * 70)

    # Test on LDT category
    category = "LDT"
    rag = CategoryRAG(category=category)

    # Show stats
    stats = rag.get_stats()
    print(f"\n📊 {category} Statistics:")
    for key, value in stats.items():
        print(f"   {key}: {value}")

    # Test queries
    test_query = rag.test_questions[0]
    result = rag.classify(test_query)

    print(f"\n📝 Sample Classification:")
    print(f"   Query: {result['query']}")
    print(f"   Predicted: {result['predicted_tag']}")
    print(f"   Confidence: {result['confidence']:.4f}")
    print(f"   Meets threshold: {result['meets_threshold']}")

    # Evaluate
    eval_results = rag.evaluate(use_test_set=True)
    print(f"\n🎯 Test Set Results:")
    print(f"   Accuracy: {eval_results['accuracy']:.2%}")
    print(f"   Top-3 Accuracy: {eval_results['top3_accuracy']:.2%}")
    print(f"   Top-5 Accuracy: {eval_results['top5_accuracy']:.2%}")
    print(f"   Avg Confidence: {eval_results['average_confidence']:.4f}")


if __name__ == "__main__":
    main()
