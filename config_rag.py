#!/usr/bin/env python3
"""
Configuration for Category-specific RAG Systems
"""

from pathlib import Path
from typing import Dict

class RAGConfig:
    """Centralized configuration for RAG systems"""

    # Model configuration
    MODEL_NAME = "google/embeddinggemma-300m"
    EMBEDDING_DIM = 768  # Full dimension, supports MRL: 768, 512, 256, 128
    TRUST_REMOTE_CODE = True

    # EmbeddingGemma prompt templates (from official model card)
    QUERY_PROMPT_TEMPLATE = "task: search result | query: {query}"
    DOCUMENT_PROMPT_TEMPLATE = "title: {title} | text: {text}"
    DEFAULT_TITLE = "none"

    # FAISS configuration
    USE_NORMALIZED_EMBEDDINGS = True  # Required for IndexFlatIP cosine similarity
    INDEX_TYPE = "IndexFlatIP"  # Inner product (cosine for normalized)

    # Encoding parameters
    BATCH_SIZE = 32
    SHOW_PROGRESS_BAR = False
    CONVERT_TO_NUMPY = True
    NORMALIZE_EMBEDDINGS = True

    # Default confidence thresholds per category (can be customized)
    DEFAULT_CONFIDENCE_THRESHOLDS = {
        'KHATIYAN': 0.75,
        'LDT': 0.75,
        'LSG': 0.75,
        'MUTATION': 0.75
    }

    # Retrieval parameters
    TOP_K_SIMILAR = 3  # Number of similar documents to retrieve

    # Data paths
    DATA_DIR = Path("complete_data/semantic-search-pipeline")
    CACHE_DIR = Path("rag_cache")

    # Category configurations
    CATEGORIES = {
        'KHATIYAN': {
            'train_file': 'khatiyan_train.csv',
            'test_file': 'khatiyan_test.csv',
            'queries_file': 'Khatiyan_queries_with_tags.csv'  # Note: capital K
        },
        'LDT': {
            'train_file': 'ldt_train.csv',
            'test_file': 'ldt_test.csv',
            'queries_file': 'ldt_queries_with_tags.csv'
        },
        'LSG': {
            'train_file': 'lsg_train.csv',
            'test_file': 'lsg_test.csv',
            'queries_file': 'lsg_queries_with_tags.csv'
        },
        'MUTATION': {
            'train_file': 'mutation_train.csv',
            'test_file': 'mutation_test.csv',
            'queries_file': 'mutation_queries_with_tags.csv'
        }
    }

    @classmethod
    def get_category_paths(cls, category: str) -> Dict[str, Path]:
        """Get file paths for a category"""
        category_dir = cls.DATA_DIR / category
        config = cls.CATEGORIES[category]

        return {
            'train': category_dir / config['train_file'],
            'test': category_dir / config['test_file'],
            'queries': category_dir / config['queries_file'],
            'cache_dir': cls.CACHE_DIR / category
        }

    @classmethod
    def get_cache_paths(cls, category: str) -> Dict[str, Path]:
        """Get cache paths for a category"""
        cache_dir = cls.CACHE_DIR / category
        cache_dir.mkdir(parents=True, exist_ok=True)

        return {
            'index': cache_dir / f"faiss_index_{cls.EMBEDDING_DIM}d.index",
            'metadata': cache_dir / f"metadata_{cls.EMBEDDING_DIM}d.pkl",
            'embeddings': cache_dir / f"embeddings_{cls.EMBEDDING_DIM}d.npy"
        }

    @classmethod
    def format_query_prompt(cls, query: str) -> str:
        """Format query with EmbeddingGemma prompt template"""
        return cls.QUERY_PROMPT_TEMPLATE.format(query=query)

    @classmethod
    def format_document_prompt(cls, text: str, title: str = None) -> str:
        """Format document with EmbeddingGemma prompt template"""
        return cls.DOCUMENT_PROMPT_TEMPLATE.format(
            title=title or cls.DEFAULT_TITLE,
            text=text
        )


# Create singleton config instance
config = RAGConfig()
