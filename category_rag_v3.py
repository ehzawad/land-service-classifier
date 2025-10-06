#!/usr/bin/env python3
"""
Category-specific RAG System V3: Two-stage Reranking
Stage 1: Tag-level filtering for broad recall
Stage 2: Question-level reranking for precise ranking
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


class CategoryRAGv3:
    """
    Two-stage RAG system:
    1. Tag-level filtering: Get top-K candidate tags (broad recall)
    2. Question-level reranking: Find best question per tag and rerank
    """

    def __init__(self,
                 category: str,
                 model: Optional[SentenceTransformer] = None,
                 confidence_threshold: Optional[float] = None,
                 use_cache: bool = True,
                 learn_threshold: bool = True):
        """
        Initialize Category RAG V3

        Args:
            category: Category name (KHATIYAN, LDT, LSG, MUTATION)
            model: Pre-loaded SentenceTransformer model (optional)
            confidence_threshold: Minimum confidence threshold
            use_cache: Whether to use cached FAISS indexes
            learn_threshold: Whether to learn optimal threshold from validation data
        """
        self.category = category
        self.use_cache = use_cache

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

        # Build indexes (both tag-level and question-level)
        self._build_tag_index()
        self._build_question_index()

        # Set initial confidence threshold
        self.confidence_threshold = confidence_threshold or config.DEFAULT_CONFIDENCE_THRESHOLDS.get(category, 0.75)

        # Optionally learn better threshold
        if learn_threshold:
            self.confidence_threshold = self._learn_confidence_threshold()

        logger.info(f"✓ {category} RAG V3 initialized with threshold {self.confidence_threshold:.4f}")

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
        self.tag_to_indices = {tag: [] for tag in self.unique_tags}

        for idx, (question, tag) in enumerate(zip(self.train_questions, self.train_tags)):
            self.tag_to_questions[tag].append(question)
            self.tag_to_indices[tag].append(idx)

        logger.info(f"  Training: {len(self.train_questions)} questions, {len(self.unique_tags)} tags")
        logger.info(f"  Test: {len(self.test_questions)} questions")

    def _build_tag_index(self):
        """Build tag-level FAISS index (averaged embeddings per tag)"""
        cache_dir = config.CACHE_DIR / self.category
        cache_file = cache_dir / f"tag_index_{config.EMBEDDING_DIM}d.index"
        metadata_file = cache_dir / f"tag_metadata_{config.EMBEDDING_DIM}d.pkl"

        if self.use_cache and cache_file.exists() and metadata_file.exists():
            logger.info(f"  Loading cached tag index from {cache_file}")
            self.tag_index = faiss.read_index(str(cache_file))
            with open(metadata_file, 'rb') as f:
                metadata = pickle.load(f)
                self.tag_embeddings_map = metadata['tag_embeddings_map']
            return

        logger.info(f"  Building tag-level index...")
        tag_embeddings_list = []
        self.tag_embeddings_map = {}  # tag -> embedding

        for tag in self.unique_tags:
            # Get all questions for this tag
            tag_questions = self.tag_to_questions[tag]

            # Create prompted documents
            prompted_questions = [
                config.format_document_prompt(q, title=tag)
                for q in tag_questions
            ]

            # Encode all questions for this tag
            question_embeddings = self.model.encode(
                prompted_questions,
                normalize_embeddings=True,
                show_progress_bar=False
            )

            # Average and re-normalize
            tag_embedding = np.mean(question_embeddings, axis=0)
            tag_embedding = tag_embedding / np.linalg.norm(tag_embedding)

            tag_embeddings_list.append(tag_embedding)
            self.tag_embeddings_map[tag] = tag_embedding

        # Build FAISS index
        tag_embeddings = np.vstack(tag_embeddings_list).astype('float32')
        self.tag_index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
        self.tag_index.add(tag_embeddings)

        # Cache
        if self.use_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.tag_index, str(cache_file))
            with open(metadata_file, 'wb') as f:
                pickle.dump({'tag_embeddings_map': self.tag_embeddings_map}, f)
            logger.info(f"  ✓ Tag index cached")

    def _build_question_index(self):
        """Build question-level data structures for reranking"""
        logger.info(f"  Building question-level embeddings...")

        # Encode all training questions with prompts
        prompted_questions = [
            config.format_document_prompt(q, title=tag)
            for q, tag in zip(self.train_questions, self.train_tags)
        ]

        self.question_embeddings = self.model.encode(
            prompted_questions,
            normalize_embeddings=True,
            show_progress_bar=False
        ).astype('float32')

        logger.info(f"  ✓ Encoded {len(self.train_questions)} questions")

    def _get_best_question_score_for_tag(self, query_embedding: np.ndarray, tag: str) -> Tuple[float, str]:
        """
        Find the best matching question within a specific tag

        Args:
            query_embedding: Query embedding (normalized)
            tag: Tag to search within

        Returns:
            (best_score, best_question)
        """
        # Get indices of all questions for this tag
        question_indices = self.tag_to_indices[tag]

        # Get embeddings for these questions
        tag_question_embeddings = self.question_embeddings[question_indices]

        # Compute similarities
        similarities = np.dot(tag_question_embeddings, query_embedding)

        # Get best match
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        best_question = self.train_questions[question_indices[best_idx]]

        return float(best_score), best_question

    def classify(self, query: str, top_k: int = 3, top_k_tags_filter: int = 5) -> Dict:
        """
        Two-stage classification with reranking

        Args:
            query: User question
            top_k: Number of final results to return
            top_k_tags_filter: Number of candidate tags to get in stage 1

        Returns:
            Dict with predicted tag, confidence, and similar questions
        """
        # Encode query with proper prompt
        query_prompted = config.format_query_prompt(query)
        query_embedding = self.model.encode(
            query_prompted,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        # STAGE 1: Tag-level filtering (broad recall)
        tag_scores, tag_indices = self.tag_index.search(
            query_embedding.reshape(1, -1).astype('float32'),
            min(top_k_tags_filter, len(self.unique_tags))
        )

        candidate_tags = [self.unique_tags[idx] for idx in tag_indices[0]]
        candidate_tag_scores = tag_scores[0]

        # STAGE 2: Question-level reranking
        reranked_results = []

        for tag, tag_score in zip(candidate_tags, candidate_tag_scores):
            # Find best matching question within this tag
            best_question_score, best_question = self._get_best_question_score_for_tag(
                query_embedding, tag
            )

            reranked_results.append({
                'tag': tag,
                'tag_score': float(tag_score),
                'question_score': best_question_score,
                'final_score': best_question_score,  # Use question score for ranking
                'best_question': best_question
            })

        # Sort by question scores (rerank)
        reranked_results.sort(key=lambda x: x['final_score'], reverse=True)

        # Build response
        top_result = reranked_results[0]

        # Get top-k similar questions from the predicted tag
        predicted_tag = top_result['tag']
        similar_questions = self._get_similar_questions_from_tag(
            query_embedding, predicted_tag, top_k=top_k
        )

        return {
            'predicted_tag': predicted_tag,
            'confidence': top_result['final_score'],
            'meets_threshold': top_result['final_score'] >= self.confidence_threshold,
            'similar_questions': similar_questions,
            'top_tags': reranked_results[:top_k],  # Include reranked tags
            'stage1_tag_score': top_result['tag_score'],  # For analysis
            'stage2_question_score': top_result['question_score']
        }

    def _get_similar_questions_from_tag(self, query_embedding: np.ndarray, tag: str, top_k: int = 3) -> List[Dict]:
        """Get top-k similar questions from a specific tag"""
        question_indices = self.tag_to_indices[tag]
        tag_question_embeddings = self.question_embeddings[question_indices]

        # Compute similarities
        similarities = np.dot(tag_question_embeddings, query_embedding)

        # Get top-k
        top_k = min(top_k, len(similarities))
        top_indices = np.argsort(similarities)[::-1][:top_k]

        similar_questions = []
        for idx in top_indices:
            global_idx = question_indices[idx]
            similar_questions.append({
                'question': self.train_questions[global_idx],
                'tag': tag,
                'similarity': float(similarities[idx])
            })

        return similar_questions

    def _learn_confidence_threshold(self, target_accuracy: float = 0.95) -> float:
        """
        Learn optimal confidence threshold from validation split

        Args:
            target_accuracy: Target accuracy for threshold learning

        Returns:
            Learned threshold value
        """
        # Use first 20% of training as validation
        val_size = int(len(self.train_questions) * 0.2)
        val_questions = self.train_questions[:val_size]
        val_tags = self.train_tags[:val_size]

        # Get predictions
        confidences_correct = []

        for question, true_tag in zip(val_questions, val_tags):
            result = self.classify(question, top_k=1)
            if result['predicted_tag'] == true_tag:
                confidences_correct.append(result['confidence'])

        if not confidences_correct:
            return 0.75  # Fallback

        confidences_correct = sorted(confidences_correct)

        # Find threshold that captures target_accuracy of correct predictions
        threshold_idx = int((1 - target_accuracy) * len(confidences_correct))
        learned_threshold = confidences_correct[threshold_idx]

        logger.info(f"  Learned threshold: {learned_threshold:.4f} (from {len(confidences_correct)} correct predictions)")

        return learned_threshold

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
            result = self.classify(question, top_k=5, top_k_tags_filter=5)

            predictions.append(result['predicted_tag'])
            confidences.append(result['confidence'])

            # Check top-3 and top-5
            predicted_tags = [r['tag'] for r in result['top_tags']]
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
            'confidence_threshold': self.confidence_threshold,
            'tag_index_size': self.tag_index.ntotal,
            'question_embeddings_size': len(self.question_embeddings)
        }


def main():
    """Test CategoryRAGv3 on LDT category"""
    print("=" * 70)
    print("CATEGORY RAG V3: TWO-STAGE RERANKING TEST")
    print("=" * 70)

    # Test on LDT (most challenging category)
    print("\nTesting on LDT category...")
    rag = CategoryRAGv3(category='LDT', learn_threshold=True)

    # Show stats
    stats = rag.get_stats()
    print(f"\nRAG Statistics:")
    print(f"  Training samples: {stats['training_samples']}")
    print(f"  Test samples: {stats['test_samples']}")
    print(f"  Unique tags: {stats['unique_tags']}")
    print(f"  Confidence threshold: {stats['confidence_threshold']:.4f}")

    # Test query
    print("\n" + "=" * 70)
    print("TEST QUERY ANALYSIS")
    print("=" * 70)

    test_query = "ভূমি উন্নয়ন কর কিভাবে দেব?"
    print(f"\nQuery: '{test_query}'")

    result = rag.classify(test_query, top_k=3, top_k_tags_filter=5)

    print(f"\nPredicted Tag: {result['predicted_tag']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Meets Threshold: {result['meets_threshold']}")
    print(f"\nStage 1 (Tag score): {result['stage1_tag_score']:.4f}")
    print(f"Stage 2 (Question score): {result['stage2_question_score']:.4f}")

    print(f"\nTop-5 Tags (after reranking):")
    for i, tag_info in enumerate(result['top_tags'], 1):
        print(f"  {i}. {tag_info['tag']}")
        print(f"     Tag score: {tag_info['tag_score']:.4f}")
        print(f"     Best question score: {tag_info['question_score']:.4f}")
        print(f"     Final score: {tag_info['final_score']:.4f}")

    print(f"\nTop-3 Similar Questions:")
    for i, q in enumerate(result['similar_questions'], 1):
        print(f"  {i}. {q['question'][:60]}...")
        print(f"     Similarity: {q['similarity']:.4f}")

    # Full evaluation
    print("\n" + "=" * 70)
    print("FULL EVALUATION ON TEST SET")
    print("=" * 70)

    eval_results = rag.evaluate(use_test_set=True)

    print(f"\nResults:")
    print(f"  Test Samples: {eval_results['total_samples']}")
    print(f"  Top-1 Accuracy: {eval_results['accuracy']:.2%}")
    print(f"  Top-3 Accuracy: {eval_results['top3_accuracy']:.2%}")
    print(f"  Top-5 Accuracy: {eval_results['top5_accuracy']:.2%}")
    print(f"  Avg Confidence: {eval_results['average_confidence']:.4f}")
    print(f"  Median Confidence: {eval_results['median_confidence']:.4f}")


if __name__ == "__main__":
    main()
