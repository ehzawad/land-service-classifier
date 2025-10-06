#!/usr/bin/env python3
"""
Semantic Similarity Search Module
Uses FAISS indexes for fast similarity search within categories
"""

import numpy as np
import faiss
import json
import os
from typing import List, Tuple, Dict, Optional
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')


class SemanticSearchEngine:
    """Semantic search engine using FAISS indexes"""

    def __init__(self,
                 faiss_indexes_dir: str = "faiss_indexes",
                 model_name: str = "google/embeddinggemma-300m",
                 tag_answer_file: Optional[str] = None):
        """
        Initialize semantic search engine

        Args:
            faiss_indexes_dir: Directory containing FAISS indexes
            model_name: Embedding model name
            tag_answer_file: Optional path to tag_answer.csv mapping file
        """
        print(f"Loading SemanticSearchEngine...")
        print(f"   Embedding model: {model_name}")

        # Load embedding model
        self.model = SentenceTransformer(model_name)

        # Load FAISS indexes and metadata
        self.categories = ['KHATIYAN', 'LDT', 'LSG', 'MUTATION']
        self.indexes = {}
        self.tag_lists = {}
        self.metadata = {}

        for category in self.categories:
            self._load_category_index(category, faiss_indexes_dir)

        # Load tag-answer mapping if provided
        self.tag_to_answer = {}
        if tag_answer_file and os.path.exists(tag_answer_file):
            import pandas as pd
            df = pd.read_csv(tag_answer_file)
            self.tag_to_answer = dict(zip(df['tag'], df['answer']))
            print(f"   Loaded {len(self.tag_to_answer)} tag-answer pairs")

        print(f"SemanticSearchEngine loaded successfully!")
        print(f"   Total categories: {len(self.categories)}")
        print(f"   Total tags indexed: {sum(len(tags) for tags in self.tag_lists.values())}")

    def _load_category_index(self, category: str, base_dir: str):
        """Load FAISS index and metadata for a category"""
        category_dir = os.path.join(base_dir, category)

        # Load FAISS index
        index_path = os.path.join(category_dir, "index.faiss")
        self.indexes[category] = faiss.read_index(index_path)

        # Load metadata
        metadata_path = os.path.join(category_dir, "metadata.json")
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata[category] = json.load(f)

        # Extract tag list
        self.tag_lists[category] = self.metadata[category]['tag_list']

        print(f"   Loaded {category}: {len(self.tag_lists[category])} tags")

    def encode_query(self, query: str) -> np.ndarray:
        """Encode query with task prompt"""
        prompted_query = f"task: retrieval | query: {query}"
        embedding = self.model.encode(
            [prompted_query],
            show_progress_bar=False,
            normalize_embeddings=True
        )
        return embedding[0].astype('float32')

    def search(self,
               query: str,
               category: str,
               top_k: int = 3) -> List[Dict]:
        """
        Search for most similar tags in a category

        Args:
            query: User query
            category: Category to search in (KHATIYAN, LDT, LSG, MUTATION)
            top_k: Number of top results to return

        Returns:
            List of dicts with keys: tag, score, answer (if available)
        """
        if category not in self.categories:
            raise ValueError(f"Invalid category: {category}. Must be one of {self.categories}")

        # Encode query
        query_embedding = self.encode_query(query).reshape(1, -1)

        # Search in FAISS index
        index = self.indexes[category]
        top_k = min(top_k, index.ntotal)  # Don't ask for more than available

        distances, indices = index.search(query_embedding, top_k)

        # Build results
        results = []
        tag_list = self.tag_lists[category]

        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            tag = tag_list[idx]
            result = {
                'rank': i + 1,
                'tag': tag,
                'score': float(dist),  # Cosine similarity score
                'category': category
            }

            # Add answer if available
            if tag in self.tag_to_answer:
                result['answer'] = self.tag_to_answer[tag]

            results.append(result)

        return results

    def search_all_categories(self,
                              query: str,
                              top_k_per_category: int = 1) -> List[Dict]:
        """
        Search across all categories and return top results

        Args:
            query: User query
            top_k_per_category: Number of top results per category

        Returns:
            List of results sorted by score (descending)
        """
        all_results = []

        for category in self.categories:
            results = self.search(query, category, top_k_per_category)
            all_results.extend(results)

        # Sort by score descending
        all_results.sort(key=lambda x: x['score'], reverse=True)

        return all_results

    def get_answer(self, tag: str) -> Optional[str]:
        """Get answer for a specific tag"""
        return self.tag_to_answer.get(tag)

    def get_category_tags(self, category: str) -> List[str]:
        """Get all tags for a category"""
        return self.tag_lists.get(category, [])

    def get_all_tags(self) -> Dict[str, List[str]]:
        """Get all tags organized by category"""
        return self.tag_lists.copy()


def main():
    """Demo the semantic search engine"""
    print("=" * 70)
    print("Semantic Search Engine Demo")
    print("=" * 70)

    # Initialize search engine
    engine = SemanticSearchEngine()

    # Example queries
    test_queries = [
        ("আমার খতিয়ান দরকার", "KHATIYAN"),
        ("ভূমি উন্নয়ন কর কিভাবে দিব?", "LDT"),
        ("পাসওয়ার্ড ভুলে গেছি", "LSG"),
        ("নামজারি করতে কি কি লাগবে?", "MUTATION"),
    ]

    print("\n" + "=" * 70)
    print("Testing Category-Specific Search")
    print("=" * 70)

    for query, category in test_queries:
        print(f"\nQuery: '{query}'")
        print(f"Category: {category}")
        print("-" * 70)

        results = engine.search(query, category, top_k=3)

        for result in results:
            print(f"  {result['rank']}. Tag: {result['tag']}")
            print(f"     Score: {result['score']:.4f}")
            if 'answer' in result:
                print(f"     Answer: {result['answer'][:100]}...")
            print()

    # Test cross-category search
    print("\n" + "=" * 70)
    print("Testing Cross-Category Search")
    print("=" * 70)

    query = "খতিয়ান কি?"
    print(f"\nQuery: '{query}'")
    print("-" * 70)

    results = engine.search_all_categories(query, top_k_per_category=2)

    for result in results[:5]:  # Show top 5 overall
        print(f"  {result['rank']}. [{result['category']}] {result['tag']}")
        print(f"     Score: {result['score']:.4f}")
        print()


if __name__ == "__main__":
    main()
