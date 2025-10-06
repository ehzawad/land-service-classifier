#!/usr/bin/env python3
"""
Integrated RAG Pipeline: Classification + Category-specific RAG V3
Combines GemmaClassifier routing with two-stage reranking RAG systems
"""

from gemma_classifier import GemmaClassifier
from category_rag_v3 import CategoryRAGv3
from config_rag import config
from typing import Dict, List, Optional
from sentence_transformers import SentenceTransformer
import torch
import logging
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IntegratedRAGPipeline:
    """
    Integrated RAG Pipeline
    Architecture: User Query → Classification → Category RAG → Tag + Confidence
    """

    def __init__(self,
                 classifier_model_dir: str = "./gemma_model",
                 category_confidence_thresholds: Optional[Dict[str, float]] = None,
                 use_cache: bool = True):
        """
        Initialize integrated RAG pipeline

        Args:
            classifier_model_dir: Directory containing trained classification model
            category_confidence_thresholds: Custom confidence thresholds per category
            use_cache: Whether to use cached FAISS indexes
        """
        print("=" * 70)
        print("Initializing Integrated RAG Pipeline")
        print("=" * 70)

        # Load classification model
        print("\n[1/3] Loading Classification Model...")
        self.classifier = GemmaClassifier()
        self.classifier.load_model(classifier_model_dir)
        print("   ✓ Classification model loaded")

        # Load shared embedding model (to avoid loading 4 times)
        print("\n[2/3] Loading Shared EmbeddingGemma Model...")
        self.embedding_model = SentenceTransformer(
            config.MODEL_NAME,
            trust_remote_code=config.TRUST_REMOTE_CODE,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        print("   ✓ EmbeddingGemma model loaded")

        # Initialize category-specific RAG systems
        print("\n[3/3] Loading Category-specific RAG Systems...")
        self.category_rags = {}

        # Get confidence thresholds (use defaults if not provided)
        thresholds = category_confidence_thresholds or config.DEFAULT_CONFIDENCE_THRESHOLDS

        for category in ['KHATIYAN', 'LDT', 'LSG', 'MUTATION']:
            self.category_rags[category] = CategoryRAGv3(
                category=category,
                model=self.embedding_model,  # Share the model
                confidence_threshold=thresholds.get(category),
                use_cache=use_cache,
                learn_threshold=False  # Use provided/default thresholds
            )

        print("\n" + "=" * 70)
        print("Pipeline Ready!")
        print("=" * 70)

    def predict(self,
                query: str,
                top_k: int = 3,
                return_category_confidence: bool = False) -> Dict:
        """
        Process query through the complete RAG pipeline

        Args:
            query: User question
            top_k: Number of top similar tags to return from RAG
            return_category_confidence: Include classification confidence scores

        Returns:
            Dict containing:
                - query: Original query
                - predicted_category: Predicted category from classifier
                - predicted_tag: Most similar tag from category RAG
                - confidence: RAG similarity score
                - meets_threshold: Whether confidence meets category threshold
                - similar_questions: List of top-k similar questions from RAG
                - category_confidence: Category prediction scores (optional)
        """
        # Step 1: Classify query to get category
        predicted_category, category_scores = self.classifier.predict(
            query,
            return_confidence=True
        )

        # Step 2: Use category-specific RAG to find most similar tag
        category_rag = self.category_rags[predicted_category]
        rag_result = category_rag.classify(query, top_k=top_k)

        # Step 3: Build response
        response = {
            'query': query,
            'predicted_category': predicted_category,
            'predicted_tag': rag_result['predicted_tag'],
            'confidence': rag_result['confidence'],
            'meets_threshold': rag_result['meets_threshold'],
            'similar_questions': rag_result['similar_questions'],
        }

        # Add category confidence if requested
        if return_category_confidence:
            response['category_confidence'] = category_scores

        return response

    def predict_batch(self,
                      queries: List[str],
                      top_k: int = 1) -> List[Dict]:
        """
        Process multiple queries

        Args:
            queries: List of user questions
            top_k: Number of top results per query

        Returns:
            List of prediction results
        """
        results = []
        for query in queries:
            result = self.predict(query, top_k=top_k)
            results.append(result)
        return results

    def explain_prediction(self, query: str, top_k: int = 3) -> str:
        """
        Get human-readable explanation of prediction

        Args:
            query: User question
            top_k: Number of similar questions to show

        Returns:
            Formatted explanation string
        """
        result = self.predict(query, top_k=top_k, return_category_confidence=True)

        explanation = []
        explanation.append("=" * 70)
        explanation.append("RAG PIPELINE PREDICTION EXPLANATION")
        explanation.append("=" * 70)
        explanation.append(f"\nQuery: '{query}'")
        explanation.append("\n" + "-" * 70)
        explanation.append("STEP 1: Classification Routing")
        explanation.append("-" * 70)
        explanation.append(f"Predicted Category: {result['predicted_category']}")
        explanation.append("\nCategory Confidence Scores:")

        for cat, score in sorted(result['category_confidence'].items(),
                                 key=lambda x: x[1], reverse=True):
            bar = "█" * int(score * 30)
            explanation.append(f"  {cat:12} {score:.4f} {bar}")

        explanation.append("\n" + "-" * 70)
        explanation.append("STEP 2: Category-specific RAG Search")
        explanation.append("-" * 70)
        explanation.append(f"Searching within: {result['predicted_category']} category")
        explanation.append(f"Confidence Threshold: "
                          f"{self.category_rags[result['predicted_category']].confidence_threshold:.4f}")
        explanation.append(f"\nTop {len(result['similar_questions'])} Similar Questions (RAG):")

        for i, sim_q in enumerate(result['similar_questions'], 1):
            explanation.append(f"\n  {i}. {sim_q['question'][:80]}...")
            explanation.append(f"     Tag: {sim_q['tag']}")
            explanation.append(f"     Similarity: {sim_q['similarity']:.4f}")

        explanation.append("\n" + "-" * 70)
        explanation.append("FINAL RESULT")
        explanation.append("-" * 70)
        explanation.append(f"Predicted Tag: {result['predicted_tag']}")
        explanation.append(f"RAG Confidence: {result['confidence']:.4f}")
        explanation.append(f"Meets Threshold: {result['meets_threshold']}")

        explanation.append("\n" + "=" * 70)

        return "\n".join(explanation)

    def get_pipeline_stats(self) -> Dict:
        """Get comprehensive pipeline statistics"""
        stats = {
            'classification_model': self.classifier.category_full_names,
            'embedding_model': config.MODEL_NAME,
            'embedding_dim': config.EMBEDDING_DIM,
            'categories': {}
        }

        for category, rag in self.category_rags.items():
            stats['categories'][category] = rag.get_stats()

        return stats


def main():
    """Demo the integrated RAG pipeline"""
    print("\n" + "=" * 70)
    print("INTEGRATED RAG PIPELINE DEMO")
    print("=" * 70)

    # Initialize pipeline
    pipeline = IntegratedRAGPipeline()

    # Test queries from different categories
    test_queries = [
        "খতিয়ান কি?",
        "ভূমি উন্নয়ন কর কিভাবে দেব?",
        "পাসওয়ার্ড ভুলে গেছি কি করব?",
        "নামজারির জন্য কি কি কাগজপত্র লাগবে?",
        "মৌজা ম্যাপ কিভাবে পাবো?",
        "ভূমি উন্নয়ন কর দাখিলা কোথায় পাব?",
    ]

    print("\n" + "=" * 70)
    print("QUICK PREDICTIONS")
    print("=" * 70)

    for query in test_queries:
        result = pipeline.predict(query, top_k=1)
        status = "✅" if result['meets_threshold'] else "⚠️"
        print(f"\n{status} Query: '{query[:60]}...'")
        print(f"   → Category: {result['predicted_category']}")
        print(f"   → Tag: {result['predicted_tag']}")
        print(f"   → RAG Confidence: {result['confidence']:.4f}")
        print(f"   → Meets Threshold: {result['meets_threshold']}")

    # Detailed explanation for one query
    print("\n\n" + "=" * 70)
    print("DETAILED EXPLANATION EXAMPLE")
    print("=" * 70)

    explanation = pipeline.explain_prediction("খতিয়ান কি?", top_k=3)
    print(explanation)

    # Show pipeline stats
    print("\n" + "=" * 70)
    print("PIPELINE STATISTICS")
    print("=" * 70)

    stats = pipeline.get_pipeline_stats()
    print(f"\nEmbedding Model: {stats['embedding_model']}")
    print(f"Embedding Dimension: {stats['embedding_dim']}")
    print(f"\nCategory RAG Systems:")

    for category, cat_stats in stats['categories'].items():
        print(f"\n  {category}:")
        print(f"    Training Samples: {cat_stats['training_samples']}")
        print(f"    Test Samples: {cat_stats['test_samples']}")
        print(f"    Unique Tags: {cat_stats['unique_tags']}")
        print(f"    Confidence Threshold: {cat_stats['confidence_threshold']:.4f}")


if __name__ == "__main__":
    main()
