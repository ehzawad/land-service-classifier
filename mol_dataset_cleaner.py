#!/usr/bin/env python3
"""
Remove exact duplicates from test set to fix data leakage
"""

import pandas as pd
import hashlib

def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    return text.strip().lower()

def create_question_hash(question: str) -> str:
    """Create a hash of the normalized question."""
    normalized = normalize_text(question)
    return hashlib.md5(normalized.encode('utf-8')).hexdigest()

def remove_duplicates():
    """Remove exact duplicates from test set."""
    print("🏛️  Ministry of Land (MoL) Dataset Cleaner")
    print("="*50)
    print("Loading datasets...")
    train_df = pd.read_csv('gemma_train.csv', encoding='utf-8')
    test_df = pd.read_csv('gemma_test.csv', encoding='utf-8')
    
    print(f"Original train size: {len(train_df)}")
    print(f"Original test size: {len(test_df)}")
    
    # Create set of training question hashes
    train_hashes = set()
    for _, row in train_df.iterrows():
        question_hash = create_question_hash(row['question'])
        train_hashes.add(question_hash)
    
    # Filter test set to remove duplicates
    duplicate_indices = []
    for idx, row in test_df.iterrows():
        question_hash = create_question_hash(row['question'])
        if question_hash in train_hashes:
            duplicate_indices.append(idx)
            print(f"Removing duplicate: {row['question']}")
    
    # Remove duplicates
    test_df_clean = test_df.drop(duplicate_indices)
    
    print(f"\nRemoved {len(duplicate_indices)} duplicates from test set")
    print(f"New test size: {len(test_df_clean)}")
    
    # Save cleaned test set
    test_df_clean.to_csv('mol_test_dataset.csv', index=False, encoding='utf-8')
    print("Saved cleaned test set to 'mol_test_dataset.csv'")
    
    # Show what was removed
    print("\nRemoved questions:")
    for idx in duplicate_indices:
        print(f"- {test_df.loc[idx, 'question']}")

if __name__ == "__main__":
    remove_duplicates()