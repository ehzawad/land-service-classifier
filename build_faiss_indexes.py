#!/usr/bin/env python3
"""
Build FAISS indexes for semantic similarity search
Creates separate FAISS indexes for each category (KHATIYAN, LDT, LSG, MUTATION)
Uses gemma-embedding-300M for embeddings
"""

import numpy as np
import pandas as pd
import faiss
import json
import os
from typing import Dict, List, Tuple
from sentence_transformers import SentenceTransformer
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


class FAISSIndexBuilder:
    """Build FAISS indexes for semantic similarity search"""

    def __init__(self, model_name="google/embeddinggemma-300m"):
        """Initialize with embedding model"""
        print(f"Loading EmbeddingGemma: {model_name}")
        self.model = SentenceTransformer(model_name)
        print("EmbeddingGemma loaded successfully.")

        self.categories = ['KHATIYAN', 'LDT', 'LSG', 'MUTATION']
        self.embedding_dim = 768  # EmbeddingGemma output dimension

    def load_tag_answer_mapping(self, filepath: str = "complete_data/tag_answer.csv") -> Dict[str, str]:
        """Load tag to answer mapping (optional)"""
        if not os.path.exists(filepath):
            print(f"\n   Note: {filepath} not found (optional)")
            return {}

        print(f"\nLoading tag-answer mapping from {filepath}")
        df = pd.read_csv(filepath)
        tag_to_answer = dict(zip(df['tag'], df['answer']))
        print(f"   Loaded {len(tag_to_answer)} tag-answer pairs")
        return tag_to_answer

    def load_category_data(self, category: str) -> Tuple[List[str], List[str]]:
        """Load queries and tags for a category"""
        category_lower = category.lower()

        # Handle inconsistent naming (Khatiyan vs khatiyan)
        if category == 'KHATIYAN':
            filepath = f"complete_data/semantic-search-pipeline/{category}/Khatiyan_queries_with_tags.csv"
        else:
            filepath = f"complete_data/semantic-search-pipeline/{category}/{category_lower}_queries_with_tags.csv"

        print(f"\n   Loading {category} data from {filepath}")
        df = pd.read_csv(filepath)

        questions = df['question'].tolist()
        tags = df['tag'].tolist()

        unique_tags = df['tag'].unique()
        print(f"   {category}: {len(questions)} questions, {len(unique_tags)} unique tags")

        return questions, tags

    def create_tag_embeddings(self, questions: List[str], tags: List[str]) -> Tuple[np.ndarray, List[str]]:
        """
        Create embeddings for each unique tag by averaging all question embeddings for that tag
        Returns: (embeddings_matrix, tag_list)
        """
        # Group questions by tag
        tag_to_questions = defaultdict(list)
        for question, tag in zip(questions, tags):
            tag_to_questions[tag].append(question)

        # Create embeddings for each tag
        tag_list = []
        embeddings_list = []

        print(f"   Creating embeddings for {len(tag_to_questions)} tags...")

        for tag, tag_questions in tag_to_questions.items():
            # Encode all questions for this tag with task prompt
            prompted_questions = [f"task: retrieval | query: {q}" for q in tag_questions]
            question_embeddings = self.model.encode(
                prompted_questions,
                show_progress_bar=False,
                batch_size=32,
                normalize_embeddings=True
            )

            # Average embeddings for this tag
            avg_embedding = np.mean(question_embeddings, axis=0)
            # Re-normalize after averaging
            avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)

            tag_list.append(tag)
            embeddings_list.append(avg_embedding)

        embeddings_matrix = np.vstack(embeddings_list).astype('float32')
        print(f"   Created embedding matrix: {embeddings_matrix.shape}")

        return embeddings_matrix, tag_list

    def build_faiss_index(self, embeddings: np.ndarray) -> faiss.Index:
        """Build FAISS index with Inner Product (cosine similarity for normalized embeddings)"""
        # Using IndexFlatIP for exact cosine similarity (since embeddings are normalized)
        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(embeddings)
        print(f"   FAISS index built with {index.ntotal} vectors")
        return index

    def save_index(self, category: str, index: faiss.Index, tag_list: List[str],
                   output_dir: str = "faiss_indexes"):
        """Save FAISS index and metadata"""
        os.makedirs(output_dir, exist_ok=True)

        category_dir = os.path.join(output_dir, category)
        os.makedirs(category_dir, exist_ok=True)

        # Save FAISS index
        index_path = os.path.join(category_dir, "index.faiss")
        faiss.write_index(index, index_path)

        # Save tag list (mapping index position to tag)
        metadata_path = os.path.join(category_dir, "metadata.json")
        metadata = {
            'tag_list': tag_list,
            'num_tags': len(tag_list),
            'embedding_dim': self.embedding_dim,
            'index_type': 'IndexFlatIP',
            'model': 'google/embeddinggemma-300m'
        }

        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"   Saved to {category_dir}/")
        print(f"      - index.faiss ({index.ntotal} vectors)")
        print(f"      - metadata.json")

    def build_all_indexes(self, output_dir: str = "faiss_indexes"):
        """Build FAISS indexes for all categories"""
        print("=" * 70)
        print("Building FAISS Indexes for Semantic Similarity Search")
        print("=" * 70)

        # Load tag-answer mapping (if available)
        tag_to_answer = self.load_tag_answer_mapping()

        # Save global tag-answer mapping (if loaded)
        os.makedirs(output_dir, exist_ok=True)
        if tag_to_answer:
            with open(os.path.join(output_dir, "tag_answer_mapping.json"), 'w', encoding='utf-8') as f:
                json.dump(tag_to_answer, f, indent=2, ensure_ascii=False)

        # Build index for each category
        for category in self.categories:
            print(f"\n{'='*70}")
            print(f"Building index for {category}")
            print(f"{'='*70}")

            # Load category data
            questions, tags = self.load_category_data(category)

            # Create tag embeddings
            embeddings, tag_list = self.create_tag_embeddings(questions, tags)

            # Build FAISS index
            index = self.build_faiss_index(embeddings)

            # Save index and metadata
            self.save_index(category, index, tag_list, output_dir)

        print(f"\n{'='*70}")
        print(f"All FAISS indexes built successfully!")
        print(f"Saved to: {output_dir}/")
        print(f"{'='*70}")


def main():
    """Main function"""
    builder = FAISSIndexBuilder()
    builder.build_all_indexes()


if __name__ == "__main__":
    main()
