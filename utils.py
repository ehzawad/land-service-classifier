#!/usr/bin/env python3
"""
Utility functions for RAG pipeline
"""

import pandas as pd
from typing import Dict


def load_tag_answers(tag_answer_file: str = "tag_answer.csv") -> Dict[str, str]:
    """
    Load tag-to-answer mappings from CSV file
    
    Args:
        tag_answer_file: Path to CSV file with 'tag' and 'answer' columns
        
    Returns:
        Dictionary mapping tag names to Bengali answers
    """
    df = pd.read_csv(tag_answer_file)
    return dict(zip(df['tag'], df['answer']))

