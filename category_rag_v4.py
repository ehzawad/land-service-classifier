#!/usr/bin/env python3
"""
Category-specific RAG System V4: Representative Questions
Instead of averaging all questions per tag (V2's mistake),
pick 1-3 BEST representative questions per tag
"""

import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import pickle
import logging
from config_rag import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CategoryRAGv4:
    """
    RAG V4: Representative Questions per Tag

    Key idea: Don't average all questions (dilutes signal).
              Pick 1-3 best representative questions per tag.
    """

    def __init__(self,
                 category: str,
                 model: Optional[SentenceTransformer] = None,
                 confidence_threshold: Optional[float] = None,
                 use_cache: bool = True,
                 n_representatives: int = 3,
                 selection_method: str = 'centroid'):
        """
        Initialize Category RAG V4

        Args:
            category: Category name (KHATIYAN, LDT, LSG, MUTATION)
            model: Pre-loaded SentenceTransformer model (optional)
            confidence_threshold: Minimum confidence threshold
            use_cache: Whether to use cached FAISS indexes
            n_representatives: Number of representative questions per tag (1-3)
            selection_method: How to pick representatives ('centroid', 'diversity', 'shortest')
        """
        self.category = category
        self.use_cache = use_cache
        self.n_representatives = n_representatives
        self.selection_method = selection_method

        # Load model
        if model is None:
            logger.info(f"Loading embedding model: {config.MODEL_NAME}")
            self.model = SentenceTransformer(
                config.MODEL_NAME,
                trust_remote_code=config.TRUST_REMOTE_CODE
            )
            self.own_model = True
        else:
            self.model = model
            self.own_model = False

        # Load data
        self._load_data()

        # Build representative questions index
        self._build_representative_index()

        # Set confidence threshold
        self.confidence_threshold = confidence_threshold or config.DEFAULT_CONFIDENCE_THRESHOLDS.get(category, 0.75)

        logger.info(f"✓ {category} RAG V4 initialized: {self.total_representatives} representatives, threshold {self.confidence_threshold:.4f}")

    def _load_data(self):
        """Load training and test data for category"""
        data_dir = config.DATA_DIR / self.category

        train_file = data_dir / f"{self.category.lower()}_train.csv"
        test_file = data_dir / f"{self.category.lower()}_test.csv"

        logger.info(f"Loading data for {self.category}...")

        # Training data
        train_df = pd.read_csv(train_file)
        self.train_questions = train_df['question'].tolist()
        self.train_tags = train_df['tag'].tolist()

        # Test data
        test_df = pd.read_csv(test_file)
        self.test_questions = test_df['question'].tolist()
        self.test_tags = test_df['tag'].tolist()

        # Tag metadata
        self.unique_tags = sorted(set(self.train_tags))
        self.tag_to_questions = {tag: [] for tag in self.unique_tags}

        for question, tag in zip(self.train_questions, self.train_tags):
            self.tag_to_questions[tag].append(question)

        logger.info(f"  Training: {len(self.train_questions)} questions, {len(self.unique_tags)} tags")
        logger.info(f"  Test: {len(self.test_questions)} questions")

    def _select_representatives_centroid(self, questions: List[str], tag: str) -> List[str]:
        """
        Select representative questions closest to centroid

        Args:
            questions: List of questions for a tag
            tag: Tag name

        Returns:
            List of n_representatives questions closest to centroid
        """
        # Encode all questions with proper document prompt
        prompted_questions = [
            config.format_document_prompt(q, title=tag)
            for q in questions
        ]

        embeddings = self.model.encode(
            prompted_questions,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        # Calculate centroid
        centroid = np.mean(embeddings, axis=0)
        centroid = centroid / np.linalg.norm(centroid)  # Normalize

        # Find questions closest to centroid
        similarities = np.dot(embeddings, centroid)

        # Get top-n closest to centroid
        n_reps = min(self.n_representatives, len(questions))
        top_indices = np.argsort(similarities)[::-1][:n_reps]

        representatives = [questions[i] for i in top_indices]

        return representatives

    def _select_representatives_diversity(self, questions: List[str], tag: str) -> List[str]:
        """
        Select diverse representative questions using MaxMin sampling

        Args:
            questions: List of questions for a tag
            tag: Tag name

        Returns:
            List of diverse representative questions
        """
        # Encode all questions
        prompted_questions = [
            config.format_document_prompt(q, title=tag)
            for q in questions
        ]

        embeddings = self.model.encode(
            prompted_questions,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        n_reps = min(self.n_representatives, len(questions))

        # MaxMin sampling
        selected_indices = []

        # Start with question closest to centroid
        centroid = np.mean(embeddings, axis=0)
        centroid = centroid / np.linalg.norm(centroid)
        similarities = np.dot(embeddings, centroid)
        first_idx = np.argmax(similarities)
        selected_indices.append(first_idx)

        # Iteratively add most dissimilar question
        while len(selected_indices) < n_reps:
            max_min_dist = -1
            best_idx = -1

            for i in range(len(questions)):
                if i in selected_indices:
                    continue

                # Find minimum distance to any selected question
                min_dist = min([
                    1 - np.dot(embeddings[i], embeddings[j])
                    for j in selected_indices
                ])

                if min_dist > max_min_dist:
                    max_min_dist = min_dist
                    best_idx = i

            if best_idx >= 0:
                selected_indices.append(best_idx)
            else:
                break

        representatives = [questions[i] for i in selected_indices]

        return representatives

    def _select_representatives_shortest(self, questions: List[str], tag: str) -> List[str]:
        """
        Select shortest questions as representatives (often most canonical)

        Args:
            questions: List of questions for a tag
            tag: Tag name

        Returns:
            List of shortest questions
        """
        n_reps = min(self.n_representatives, len(questions))

        # Sort by length
        sorted_questions = sorted(questions, key=len)

        # Return n shortest
        return sorted_questions[:n_reps]

    def _build_representative_index(self):
        """Build FAISS index from representative questions"""
        cache_dir = config.CACHE_DIR / self.category
        cache_file = cache_dir / f"repr_v4_{self.selection_method}_{self.n_representatives}_index_{config.EMBEDDING_DIM}d.index"
        metadata_file = cache_dir / f"repr_v4_{self.selection_method}_{self.n_representatives}_metadata_{config.EMBEDDING_DIM}d.pkl"

        if self.use_cache and cache_file.exists() and metadata_file.exists():
            logger.info(f"  Loading cached representative index from {cache_file}")
            self.repr_index = faiss.read_index(str(cache_file))
            with open(metadata_file, 'rb') as f:
                metadata = pickle.load(f)
                self.repr_questions = metadata['repr_questions']
                self.repr_tags = metadata['repr_tags']
                self.total_representatives = metadata['total_representatives']
            return

        logger.info(f"  Building representative index ({self.selection_method} method)...")

        # Select representatives for each tag
        self.repr_questions = []
        self.repr_tags = []

        for tag in self.unique_tags:
            tag_questions = self.tag_to_questions[tag]

            # Select representatives based on method
            if self.selection_method == 'centroid':
                representatives = self._select_representatives_centroid(tag_questions, tag)
            elif self.selection_method == 'diversity':
                representatives = self._select_representatives_diversity(tag_questions, tag)
            elif self.selection_method == 'shortest':
                representatives = self._select_representatives_shortest(tag_questions, tag)
            else:
                raise ValueError(f"Unknown selection method: {self.selection_method}")

            # Add to list
            for rep_q in representatives:
                self.repr_questions.append(rep_q)
                self.repr_tags.append(tag)

            logger.info(f"    {tag}: {len(representatives)} representatives from {len(tag_questions)} questions")

        self.total_representatives = len(self.repr_questions)

        # Encode all representative questions with proper prompts
        prompted_reps = [
            config.format_document_prompt(q, title=tag)
            for q, tag in zip(self.repr_questions, self.repr_tags)
        ]

        repr_embeddings = self.model.encode(
            prompted_reps,
            normalize_embeddings=True,
            show_progress_bar=False
        ).astype('float32')

        # Build FAISS index
        self.repr_index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
        self.repr_index.add(repr_embeddings)

        logger.info(f"  ✓ Built representative index: {self.total_representatives} vectors")

        # Cache
        if self.use_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.repr_index, str(cache_file))
            with open(metadata_file, 'wb') as f:
                pickle.dump({
                    'repr_questions': self.repr_questions,
                    'repr_tags': self.repr_tags,
                    'total_representatives': self.total_representatives
                }, f)
            logger.info(f"  ✓ Index cached")

    def classify(self, query: str, top_k: int = 3) -> Dict:
        """
        Classify query by finding best representative question

        Args:
            query: User question
            top_k: Number of top results to return

        Returns:
            Dict with predicted tag, confidence, and similar representatives
        """
        # Encode query with proper prompt
        query_prompted = config.format_query_prompt(query)
        query_embedding = self.model.encode(
            query_prompted,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        # Search representative index
        scores, indices = self.repr_index.search(
            query_embedding.reshape(1, -1).astype('float32'),
            min(top_k, self.total_representatives)
        )

        # Get results
        top_results = []
        for score, idx in zip(scores[0], indices[0]):
            top_results.append({
                'representative_question': self.repr_questions[idx],
                'tag': self.repr_tags[idx],
                'similarity': float(score)
            })

        # Predicted tag is the tag of best match
        predicted_tag = top_results[0]['tag']
        confidence = top_results[0]['similarity']

        return {
            'predicted_tag': predicted_tag,
            'confidence': confidence,
            'meets_threshold': confidence >= self.confidence_threshold,
            'top_representatives': top_results
        }

    def evaluate(self, use_test_set: bool = True) -> Dict:
        """
        Evaluate RAG system on test or validation set

        Args:
            use_test_set: If True, use test set; else use validation split

        Returns:
            Evaluation metrics
        """
        if use_test_set:
            eval_questions = self.test_questions
            eval_tags = self.test_tags
        else:
            val_size = int(len(self.train_questions) * 0.2)
            eval_questions = self.train_questions[:val_size]
            eval_tags = self.train_tags[:val_size]

        predictions = []
        confidences = []
        top3_correct = 0
        top5_correct = 0

        logger.info(f"Evaluating on {len(eval_questions)} samples...")

        for question, true_tag in zip(eval_questions, eval_tags):
            result = self.classify(question, top_k=5)

            predictions.append(result['predicted_tag'])
            confidences.append(result['confidence'])

            # Check top-3 and top-5
            predicted_tags = [r['tag'] for r in result['top_representatives']]
            if true_tag in predicted_tags[:3]:
                top3_correct += 1
            if true_tag in predicted_tags[:5]:
                top5_correct += 1

        # Calculate metrics
        correct = sum(1 for p, t in zip(predictions, eval_tags) if p == t)
        accuracy = correct / len(predictions)
        top3_accuracy = top3_correct / len(predictions)
        top5_accuracy = top5_correct / len(predictions)

        return {
            'accuracy': accuracy,
            'top3_accuracy': top3_accuracy,
            'top5_accuracy': top5_accuracy,
            'total_samples': len(predictions),
            'correct_predictions': correct,
            'average_confidence': np.mean(confidences),
            'median_confidence': np.median(confidences),
            'predictions': predictions,
            'true_labels': eval_tags
        }

    def get_stats(self) -> Dict:
        """Get RAG system statistics"""
        return {
            'category': self.category,
            'training_samples': len(self.train_questions),
            'test_samples': len(self.test_questions),
            'unique_tags': len(self.unique_tags),
            'total_representatives': self.total_representatives,
            'representatives_per_tag': self.n_representatives,
            'selection_method': self.selection_method,
            'confidence_threshold': self.confidence_threshold
        }


def main():
    """Test CategoryRAGv4 on LDT category with different methods"""
    print("=" * 70)
    print("CATEGORY RAG V4: REPRESENTATIVE QUESTIONS TEST")
    print("=" * 70)

    # Test on LDT (most challenging category) with different methods
    methods = ['centroid', 'diversity', 'shortest']

    for method in methods:
        print(f"\n{'='*70}")
        print(f"Testing {method.upper()} method on LDT")
        print(f"{'='*70}")

        rag = CategoryRAGv4(
            category='LDT',
            n_representatives=3,
            selection_method=method,
            use_cache=False
        )

        # Show stats
        stats = rag.get_stats()
        print(f"\nRAG Statistics ({method}):")
        print(f"  Total representatives: {stats['total_representatives']}")
        print(f"  Representatives per tag: {stats['representatives_per_tag']}")
        print(f"  Selection method: {stats['selection_method']}")

        # Evaluate
        eval_results = rag.evaluate(use_test_set=True)

        print(f"\nResults ({method}):")
        print(f"  Test Samples: {eval_results['total_samples']}")
        print(f"  Top-1 Accuracy: {eval_results['accuracy']:.2%}")
        print(f"  Top-3 Accuracy: {eval_results['top3_accuracy']:.2%}")
        print(f"  Top-5 Accuracy: {eval_results['top5_accuracy']:.2%}")
        print(f"  Avg Confidence: {eval_results['average_confidence']:.4f}")

    print("\n" + "=" * 70)
    print("TESTING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
