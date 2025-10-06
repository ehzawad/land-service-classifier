#!/usr/bin/env python3
"""
Integrated Classification + Semantic Search Pipeline
Combines:
1. GemmaClassifier (4-way classification routing)
2. SemanticSearchEngine (FAISS-based similarity search)
"""

from gemma_classifier import GemmaClassifier
from semantic_search import SemanticSearchEngine
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')


class IntegratedQAPipeline:
    """
    Integrated Question-Answering Pipeline
    Architecture: User Query → Classification → Semantic Search → Answer
    """

    def __init__(self,
                 classifier_model_dir: str = "./gemma_model",
                 faiss_indexes_dir: str = "faiss_indexes",
                 tag_answer_file: Optional[str] = None):
        """
        Initialize the integrated pipeline

        Args:
            classifier_model_dir: Directory containing trained classification model
            faiss_indexes_dir: Directory containing FAISS indexes
            tag_answer_file: Optional path to tag_answer.csv mapping
        """
        print("=" * 70)
        print("Initializing Integrated QA Pipeline")
        print("=" * 70)

        # Load classification model
        print("\n[1/2] Loading Classification Model...")
        self.classifier = GemmaClassifier()
        self.classifier.load_model(classifier_model_dir)
        print("   ✓ Classification model loaded")

        # Load semantic search engine
        print("\n[2/2] Loading Semantic Search Engine...")
        self.search_engine = SemanticSearchEngine(
            faiss_indexes_dir=faiss_indexes_dir,
            tag_answer_file=tag_answer_file
        )
        print("   ✓ Semantic search engine loaded")

        print("\n" + "=" * 70)
        print("Pipeline Ready!")
        print("=" * 70)

    def predict(self,
                query: str,
                top_k: int = 3,
                return_category_confidence: bool = False) -> Dict:
        """
        Process query through the complete pipeline

        Args:
            query: User question
            top_k: Number of top similar tags to return
            return_category_confidence: Include classification confidence scores

        Returns:
            Dict containing:
                - query: Original query
                - predicted_category: Predicted category from classifier
                - top_results: List of top-k similar tags with scores
                - best_tag: Most similar tag
                - best_score: Similarity score
                - answer: Answer (if available)
                - category_confidence: Category prediction scores (optional)
        """
        # Step 1: Classify query to get category
        predicted_category, category_scores = self.classifier.predict(
            query,
            return_confidence=True
        )

        # Step 2: Search within predicted category
        search_results = self.search_engine.search(
            query,
            category=predicted_category,
            top_k=top_k
        )

        # Step 3: Build response
        response = {
            'query': query,
            'predicted_category': predicted_category,
            'top_results': search_results,
            'best_tag': search_results[0]['tag'] if search_results else None,
            'best_score': search_results[0]['score'] if search_results else 0.0,
        }

        # Add answer if available
        if search_results and 'answer' in search_results[0]:
            response['answer'] = search_results[0]['answer']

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

    def explain_prediction(self, query: str) -> str:
        """
        Get human-readable explanation of prediction

        Args:
            query: User question

        Returns:
            Formatted explanation string
        """
        result = self.predict(query, top_k=3, return_category_confidence=True)

        explanation = []
        explanation.append("=" * 70)
        explanation.append("PREDICTION EXPLANATION")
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
        explanation.append("STEP 2: Semantic Similarity Search")
        explanation.append("-" * 70)
        explanation.append(f"Searching within: {result['predicted_category']} category")
        explanation.append(f"\nTop {len(result['top_results'])} Similar Tags:")

        for i, res in enumerate(result['top_results'], 1):
            explanation.append(f"\n  {i}. {res['tag']}")
            explanation.append(f"     Similarity Score: {res['score']:.4f}")
            if 'answer' in res:
                answer_preview = res['answer'][:100] + "..." if len(res['answer']) > 100 else res['answer']
                explanation.append(f"     Answer: {answer_preview}")

        explanation.append("\n" + "-" * 70)
        explanation.append("FINAL RESULT")
        explanation.append("-" * 70)
        explanation.append(f"Best Match: {result['best_tag']}")
        explanation.append(f"Confidence: {result['best_score']:.4f}")

        if 'answer' in result:
            explanation.append(f"\nAnswer:\n{result['answer']}")

        explanation.append("\n" + "=" * 70)

        return "\n".join(explanation)


def main():
    """Demo the integrated pipeline"""
    print("\n" + "=" * 70)
    print("INTEGRATED QA PIPELINE DEMO")
    print("=" * 70)

    # Initialize pipeline
    pipeline = IntegratedQAPipeline()

    # Test queries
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
        print(f"\nQuery: '{query}'")
        print(f"  → Category: {result['predicted_category']}")
        print(f"  → Best Match: {result['best_tag']}")
        print(f"  → Similarity: {result['best_score']:.4f}")

    # Detailed explanation for one query
    print("\n\n" + "=" * 70)
    print("DETAILED EXPLANATION EXAMPLE")
    print("=" * 70)

    explanation = pipeline.explain_prediction("খতিয়ান কি?")
    print(explanation)


if __name__ == "__main__":
    main()
