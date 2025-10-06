#!/usr/bin/env python3
"""
Category-specific RAG System V2 with Tag-level Classification
Implements tag-level embeddings for improved accuracy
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
from collections import defaultdict

from config_rag import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CategoryRAGv2:
    """
    RAG system V2 with tag-level classification

    Key improvements:
    1. Tag-level embeddings (averaged from all questions per tag)
    2. Direct query-to-tag comparison (not query-to-question)
    3. Learned confidence thresholds from validation data
    4. Hybrid: Tag prediction + similar question examples
    """

    def __init__(self,
                 category: str,
                 model: Optional[SentenceTransformer] = None,
                 confidence_threshold: Optional[float] = None,
                 use_cache: bool = True,
                 use_learned_threshold: bool = True):
        """
        Initialize category-specific RAG system V2

        Args:
            category: Category name (KHATIYAN, LDT, LSG, MUTATION)
            model: Shared SentenceTransformer model
            confidence_threshold: Manual threshold (overrides learned)
            use_cache: Whether to use cached indexes
            use_learned_threshold: Learn threshold from validation data
        """
        if category not in config.CATEGORIES:
            raise ValueError(f"Invalid category: {category}")

        self.category = category
        self.use_cache = use_cache
        self.use_learned_threshold = use_learned_threshold
        self.manual_threshold = confidence_threshold

        logger.info(f"🚀 Initializing {category} RAG V2 System...")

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

        # Cache paths
        cache_paths = config.get_cache_paths(category)
        self.tag_index_path = cache_paths['index'].parent / f"tag_index_{config.EMBEDDING_DIM}d.index"
        self.tag_metadata_path = cache_paths['metadata'].parent / f"tag_metadata_{config.EMBEDDING_DIM}d.pkl"

        # Data storage
        self.train_questions: List[str] = []
        self.train_tags: List[str] = []
        self.test_questions: List[str] = []
        self.test_tags: List[str] = []

        # Tag-level data
        self.unique_tags: List[str] = []
        self.tag_to_questions: Dict[str, List[str]] = defaultdict(list)
        self.tag_embeddings: Optional[np.ndarray] = None
        self.tag_index: Optional[faiss.Index] = None

        # Question-level index (for finding similar questions within tag)
        self.question_index: Optional[faiss.Index] = None

        # Learned threshold
        self.confidence_threshold: float = 0.75  # default

        # Initialize
        self._load_data()
        self._build_tag_to_questions_mapping()
        self._load_or_build_tag_index()

        # Learn threshold if requested
        if self.use_learned_threshold and self.manual_threshold is None:
            self._learn_confidence_threshold()
        elif self.manual_threshold is not None:
            self.confidence_threshold = self.manual_threshold

        logger.info(f"✅ {category} RAG V2 ready! "
                   f"({len(self.train_questions)} train, {len(self.test_questions)} test, "
                   f"{len(self.unique_tags)} tags, threshold={self.confidence_threshold:.4f})")

    def _load_data(self):
        """Load training and test data"""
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

    def _build_tag_to_questions_mapping(self):
        """Build mapping from tags to their questions"""
        for question, tag in zip(self.train_questions, self.train_tags):
            self.tag_to_questions[tag].append(question)

        self.unique_tags = sorted(self.tag_to_questions.keys())

        logger.info(f"   {len(self.unique_tags)} unique tags")
        for tag in self.unique_tags:
            logger.info(f"      {tag}: {len(self.tag_to_questions[tag])} questions")

    def _load_or_build_tag_index(self):
        """Load or build tag-level FAISS index"""
        if self.use_cache and self.tag_index_path.exists() and self.tag_metadata_path.exists():
            logger.info(f"📂 Loading cached tag index for {self.category}...")
            try:
                self.tag_index = faiss.read_index(str(self.tag_index_path))

                with open(self.tag_metadata_path, 'rb') as f:
                    metadata = pickle.load(f)

                # Verify metadata
                if (metadata.get('category') == self.category and
                    metadata.get('num_tags') == len(self.unique_tags)):

                    self.tag_embeddings = metadata['tag_embeddings']
                    self.unique_tags = metadata['unique_tags']

                    logger.info(f"   ✅ Loaded tag index: {self.tag_index.ntotal} tag vectors")
                    return
                else:
                    logger.info("   ⚠️ Cache mismatch, rebuilding...")
            except Exception as e:
                logger.info(f"   ⚠️ Cache load failed: {e}, rebuilding...")

        # Build new tag index
        self._build_tag_index()

        # Save
        if self.use_cache:
            logger.info(f"💾 Saving tag index for {self.category}...")
            faiss.write_index(self.tag_index, str(self.tag_index_path))

            metadata = {
                'category': self.category,
                'embedding_dim': config.EMBEDDING_DIM,
                'num_tags': len(self.unique_tags),
                'unique_tags': self.unique_tags,
                'tag_embeddings': self.tag_embeddings,
                'created_at': time.time()
            }

            with open(self.tag_metadata_path, 'wb') as f:
                pickle.dump(metadata, f)

    def _build_tag_index(self):
        """Build tag-level FAISS index by averaging question embeddings per tag"""
        logger.info(f"🔨 Building tag-level index for {self.category}...")

        tag_embeddings_list = []

        for tag in self.unique_tags:
            # Get all questions for this tag
            tag_questions = self.tag_to_questions[tag]

            # Format with document prompts
            prompted_questions = [
                config.format_document_prompt(q, title=tag)
                for q in tag_questions
            ]

            # Encode all questions for this tag
            question_embeddings = self.model.encode(
                prompted_questions,
                batch_size=config.BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=config.CONVERT_TO_NUMPY,
                normalize_embeddings=config.NORMALIZE_EMBEDDINGS
            )

            # Average to get tag-level embedding
            tag_embedding = np.mean(question_embeddings, axis=0)

            # Re-normalize after averaging
            tag_embedding = tag_embedding / np.linalg.norm(tag_embedding)

            tag_embeddings_list.append(tag_embedding)

        # Stack into matrix
        self.tag_embeddings = np.vstack(tag_embeddings_list).astype('float32')

        # Build FAISS index from tag embeddings
        self.tag_index = faiss.IndexFlatIP(self.tag_embeddings.shape[1])
        self.tag_index.add(self.tag_embeddings)

        logger.info(f"   ✅ Built tag index: {self.tag_index.ntotal} tag vectors, "
                   f"{self.tag_embeddings.shape[1]}D")

    def _learn_confidence_threshold(self, target_accuracy: float = 0.95):
        """
        Learn optimal confidence threshold from validation split

        Strategy: Find threshold that accepts top target_accuracy of correct predictions

        Args:
            target_accuracy: Target accuracy for threshold (e.g., 0.95 = accept 95% of correct predictions)
        """
        logger.info(f"🎓 Learning confidence threshold for {self.category}...")

        # Use first 20% of training as validation
        val_size = int(len(self.train_questions) * 0.2)
        val_questions = self.train_questions[:val_size]
        val_tags = self.train_tags[:val_size]

        # Get predictions and confidences
        confidences_correct = []
        confidences_incorrect = []

        for question, true_tag in zip(val_questions, val_tags):
            # Predict
            result = self._classify_to_tag(question, top_k=1)
            predicted_tag = result['predicted_tag']
            confidence = result['confidence']

            if predicted_tag == true_tag:
                confidences_correct.append(confidence)
            else:
                confidences_incorrect.append(confidence)

        # Find threshold that captures target_accuracy of correct predictions
        if confidences_correct:
            confidences_correct = sorted(confidences_correct)
            threshold_idx = int((1 - target_accuracy) * len(confidences_correct))
            learned_threshold = confidences_correct[threshold_idx] if threshold_idx < len(confidences_correct) else confidences_correct[0]

            # Ensure threshold is reasonable
            learned_threshold = max(0.5, min(0.95, learned_threshold))

            self.confidence_threshold = learned_threshold

            logger.info(f"   Learned threshold: {self.confidence_threshold:.4f}")
            logger.info(f"   Correct predictions: {len(confidences_correct)}")
            logger.info(f"   Incorrect predictions: {len(confidences_incorrect)}")
            logger.info(f"   Avg confidence (correct): {np.mean(confidences_correct):.4f}")
            if confidences_incorrect:
                logger.info(f"   Avg confidence (incorrect): {np.mean(confidences_incorrect):.4f}")
        else:
            logger.warning(f"   No correct predictions in validation, using default threshold")

    def _classify_to_tag(self, query: str, top_k: int = 3) -> Dict:
        """
        Classify query directly to tag using tag-level embeddings

        Args:
            query: Bengali text to classify
            top_k: Number of top tags to return

        Returns:
            Classification result with tag scores
        """
        # Format query with EmbeddingGemma prompt
        prompted_query = config.format_query_prompt(query)

        # Generate query embedding
        query_embedding = self.model.encode(
            [prompted_query],
            convert_to_numpy=config.CONVERT_TO_NUMPY,
            normalize_embeddings=config.NORMALIZE_EMBEDDINGS
        )

        # Search in tag index (not question index!)
        top_k = min(top_k, len(self.unique_tags))
        scores, indices = self.tag_index.search(query_embedding.astype('float32'), top_k)

        # Build tag scores
        tag_scores = {}
        top_tags = []

        for i in range(top_k):
            tag = self.unique_tags[indices[0][i]]
            score = float(scores[0][i])
            tag_scores[tag] = score
            top_tags.append({
                'tag': tag,
                'score': score,
                'rank': i + 1
            })

        # Primary prediction
        predicted_tag = top_tags[0]['tag']
        confidence = top_tags[0]['score']
        meets_threshold = confidence >= self.confidence_threshold

        return {
            'category': self.category,
            'query': query,
            'predicted_tag': predicted_tag,
            'confidence': confidence,
            'meets_threshold': meets_threshold,
            'top_tags': top_tags,
            'all_tag_scores': tag_scores
        }

    def _find_similar_questions_for_tag(self, query: str, tag: str, top_k: int = 3) -> List[Dict]:
        """
        Find similar questions within a specific tag

        Args:
            query: User query
            tag: Tag to search within
            top_k: Number of similar questions

        Returns:
            List of similar questions with scores
        """
        # Get questions for this tag
        tag_questions = self.tag_to_questions[tag]

        # Format query
        prompted_query = config.format_query_prompt(query)
        query_embedding = self.model.encode(
            [prompted_query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Format tag questions
        prompted_docs = [
            config.format_document_prompt(q, title=tag)
            for q in tag_questions
        ]
        doc_embeddings = self.model.encode(
            prompted_docs,
            batch_size=config.BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Build temporary FAISS index for this tag's questions
        temp_index = faiss.IndexFlatIP(doc_embeddings.shape[1])
        temp_index.add(doc_embeddings.astype('float32'))

        # Search
        top_k = min(top_k, len(tag_questions))
        scores, indices = temp_index.search(query_embedding.astype('float32'), top_k)

        # Build results
        similar_questions = []
        for i in range(top_k):
            similar_questions.append({
                'question': tag_questions[indices[0][i]],
                'tag': tag,
                'similarity': float(scores[0][i])
            })

        return similar_questions

    def classify(self, query: str, top_k: int = 3, include_similar_questions: bool = True) -> Dict:
        """
        Hybrid classification: Tag-level prediction + similar question examples

        Args:
            query: Bengali text to classify
            top_k: Number of top tags/questions to consider
            include_similar_questions: Whether to include similar questions

        Returns:
            Classification result with tag prediction and optional similar questions
        """
        if self.tag_index is None:
            raise RuntimeError(f"{self.category} tag index not built")

        # Step 1: Classify to tag (primary prediction)
        tag_result = self._classify_to_tag(query, top_k=top_k)

        # Step 2: Find similar questions within predicted tag (for interpretability)
        if include_similar_questions:
            similar_questions = self._find_similar_questions_for_tag(
                query,
                tag_result['predicted_tag'],
                top_k=top_k
            )
            tag_result['similar_questions'] = similar_questions

        return tag_result

    def evaluate(self, use_test_set: bool = True) -> Dict:
        """
        Evaluate tag-level classification performance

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
            logger.warning(f"⚠️  Evaluating {self.category} on training set")

        predictions = []
        confidences = []
        top3_correct = 0
        top5_correct = 0

        for question, true_tag in zip(questions, true_tags):
            result = self._classify_to_tag(question, top_k=5)
            predictions.append(result['predicted_tag'])
            confidences.append(result['confidence'])

            # Check top-K accuracy
            top_tag_names = [t['tag'] for t in result['top_tags']]
            if true_tag in top_tag_names[:3]:
                top3_correct += 1
            if true_tag in top_tag_names[:5]:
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
            'confidence_threshold': self.confidence_threshold,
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
            'faiss_index': 'Tag-level IndexFlatIP',
            'training_samples': len(self.train_questions),
            'test_samples': len(self.test_questions),
            'unique_tags': len(self.unique_tags),
            'embedding_dim': config.EMBEDDING_DIM,
            'confidence_threshold': self.confidence_threshold,
            'threshold_learned': self.use_learned_threshold and self.manual_threshold is None
        }


def main():
    """Demo of tag-level RAG"""
    print("🚀 Tag-level RAG V2 Demo")
    print("=" * 70)

    # Test on LDT category (the hardest one)
    category = "LDT"
    rag = CategoryRAGv2(category=category, use_learned_threshold=True)

    # Show stats
    stats = rag.get_stats()
    print(f"\n📊 {category} Statistics:")
    for key, value in stats.items():
        print(f"   {key}: {value}")

    # Test query
    test_query = "ভূমি উন্নয়ন কর কিভাবে দেব?"
    result = rag.classify(test_query, top_k=3, include_similar_questions=True)

    print(f"\n📝 Sample Classification:")
    print(f"   Query: {result['query']}")
    print(f"   Predicted Tag: {result['predicted_tag']}")
    print(f"   Confidence: {result['confidence']:.4f}")
    print(f"   Meets Threshold: {result['meets_threshold']}")

    print(f"\n   Top-3 Tags:")
    for tag_info in result['top_tags']:
        print(f"      {tag_info['rank']}. {tag_info['tag']}: {tag_info['score']:.4f}")

    if 'similar_questions' in result:
        print(f"\n   Similar Questions (within {result['predicted_tag']}):")
        for i, sim_q in enumerate(result['similar_questions'], 1):
            print(f"      {i}. {sim_q['question'][:60]}...")
            print(f"         Similarity: {sim_q['similarity']:.4f}")

    # Evaluate
    print(f"\n🎯 Evaluating on test set...")
    eval_results = rag.evaluate(use_test_set=True)
    print(f"\n   Test Set Results:")
    print(f"   Accuracy: {eval_results['accuracy']:.2%}")
    print(f"   Top-3 Accuracy: {eval_results['top3_accuracy']:.2%}")
    print(f"   Top-5 Accuracy: {eval_results['top5_accuracy']:.2%}")
    print(f"   Avg Confidence: {eval_results['average_confidence']:.4f}")
    print(f"   Threshold: {eval_results['confidence_threshold']:.4f}")


if __name__ == "__main__":
    main()
