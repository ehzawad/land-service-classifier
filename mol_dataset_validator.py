#!/usr/bin/env python3
"""
Data Leakage Checker for Gemma Train/Test CSV Files

This script checks if there are any identical questions in both training and test datasets,
which would indicate data leakage.
"""

import pandas as pd
import hashlib
from typing import Set, Dict, List, Tuple

def load_csv_data(file_path: str) -> pd.DataFrame:
    """Load CSV data and handle potential encoding issues."""
    try:
        # Try UTF-8 first
        df = pd.read_csv(file_path, encoding='utf-8')
        print(f"✓ Loaded {file_path} with UTF-8 encoding")
        return df
    except UnicodeDecodeError:
        try:
            # Try UTF-8 with error handling
            df = pd.read_csv(file_path, encoding='utf-8', errors='ignore')
            print(f"✓ Loaded {file_path} with UTF-8 encoding (ignoring errors)")
            return df
        except Exception as e:
            print(f"✗ Error loading {file_path}: {e}")
            return None

def normalize_text(text: str) -> str:
    """Normalize text for comparison by removing extra whitespace and converting to lowercase."""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    return text.strip().lower()

def create_question_hash(question: str) -> str:
    """Create a hash of the normalized question for exact matching."""
    normalized = normalize_text(question)
    return hashlib.md5(normalized.encode('utf-8')).hexdigest()

def check_exact_duplicates(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict:
    """Check for exact duplicate questions between train and test sets."""
    print("\n" + "="*60)
    print("CHECKING FOR EXACT DUPLICATE QUESTIONS")
    print("="*60)
    
    # Create sets of question hashes
    train_questions = set()
    test_questions = set()
    
    # Hash all training questions
    train_hash_to_question = {}
    for idx, row in train_df.iterrows():
        question = row['question'] if 'question' in row else ""
        question_hash = create_question_hash(question)
        train_questions.add(question_hash)
        train_hash_to_question[question_hash] = question
    
    # Hash all test questions and find overlaps
    test_hash_to_question = {}
    overlapping_hashes = set()
    
    for idx, row in test_df.iterrows():
        question = row['question'] if 'question' in row else ""
        question_hash = create_question_hash(question)
        test_questions.add(question_hash)
        test_hash_to_question[question_hash] = question
        
        if question_hash in train_questions:
            overlapping_hashes.add(question_hash)
    
    # Prepare results
    exact_duplicates = []
    for hash_val in overlapping_hashes:
        train_q = train_hash_to_question[hash_val]
        test_q = test_hash_to_question[hash_val]
        exact_duplicates.append({
            'hash': hash_val,
            'train_question': train_q,
            'test_question': test_q
        })
    
    print(f"Training set: {len(train_questions)} unique questions")
    print(f"Test set: {len(test_questions)} unique questions")
    print(f"Exact duplicates found: {len(exact_duplicates)}")
    
    return {
        'exact_duplicates': exact_duplicates,
        'train_unique_count': len(train_questions),
        'test_unique_count': len(test_questions),
        'overlap_count': len(overlapping_hashes)
    }

def check_similar_questions(train_df: pd.DataFrame, test_df: pd.DataFrame, similarity_threshold: float = 0.8) -> List:
    """Check for highly similar questions using basic string similarity."""
    print("\n" + "="*60)
    print("CHECKING FOR HIGHLY SIMILAR QUESTIONS")
    print("="*60)
    
    from difflib import SequenceMatcher
    
    def string_similarity(a: str, b: str) -> float:
        """Calculate string similarity ratio."""
        return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()
    
    similar_pairs = []
    train_questions = train_df['question'].tolist() if 'question' in train_df.columns else []
    test_questions = test_df['question'].tolist() if 'question' in test_df.columns else []
    
    print(f"Comparing {len(train_questions)} train questions with {len(test_questions)} test questions...")
    print(f"Similarity threshold: {similarity_threshold}")
    
    # Compare each test question with all training questions
    for test_idx, test_q in enumerate(test_questions):
        if pd.isna(test_q):
            continue
            
        for train_idx, train_q in enumerate(train_questions):
            if pd.isna(train_q):
                continue
                
            similarity = string_similarity(test_q, train_q)
            
            if similarity >= similarity_threshold and similarity < 1.0:  # Exclude exact matches
                similar_pairs.append({
                    'test_question': test_q,
                    'train_question': train_q,
                    'similarity': similarity,
                    'test_idx': test_idx,
                    'train_idx': train_idx
                })
        
        # Progress indicator
        if (test_idx + 1) % 100 == 0:
            print(f"  Processed {test_idx + 1}/{len(test_questions)} test questions")
    
    # Sort by similarity (highest first)
    similar_pairs.sort(key=lambda x: x['similarity'], reverse=True)
    
    print(f"Found {len(similar_pairs)} highly similar question pairs")
    
    return similar_pairs

def check_category_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict:
    """Check the distribution of categories in both datasets."""
    print("\n" + "="*60)
    print("CATEGORY DISTRIBUTION ANALYSIS")
    print("="*60)
    
    train_categories = train_df['category'].value_counts() if 'category' in train_df.columns else {}
    test_categories = test_df['category'].value_counts() if 'category' in test_df.columns else {}
    
    print("Training set category distribution:")
    for category, count in train_categories.items():
        print(f"  {category}: {count}")
    
    print("\nTest set category distribution:")
    for category, count in test_categories.items():
        print(f"  {category}: {count}")
    
    # Check for categories that exist in test but not in train
    train_cats = set(train_categories.keys())
    test_cats = set(test_categories.keys())
    
    only_in_test = test_cats - train_cats
    only_in_train = train_cats - test_cats
    
    if only_in_test:
        print(f"\n⚠️  Categories only in test set: {only_in_test}")
    if only_in_train:
        print(f"⚠️  Categories only in train set: {only_in_train}")
    
    return {
        'train_categories': dict(train_categories),
        'test_categories': dict(test_categories),
        'only_in_test': list(only_in_test),
        'only_in_train': list(only_in_train)
    }

def generate_report(exact_results: Dict, similar_results: List, category_results: Dict):
    """Generate a comprehensive data leakage report."""
    print("\n" + "="*60)
    print("DATA LEAKAGE ASSESSMENT REPORT")
    print("="*60)
    
    # Exact duplicates assessment
    if exact_results['overlap_count'] > 0:
        print(f"🚨 CRITICAL: Found {exact_results['overlap_count']} exact duplicate questions!")
        print("   This indicates DEFINITE data leakage.")
        
        print("\nFirst 10 exact duplicates:")
        for i, dup in enumerate(exact_results['exact_duplicates'][:10]):
            print(f"  {i+1}. \"{dup['train_question'][:100]}...\"")
        
        if len(exact_results['exact_duplicates']) > 10:
            print(f"   ... and {len(exact_results['exact_duplicates']) - 10} more")
    else:
        print("✓ No exact duplicate questions found between train and test sets")
    
    # Similar questions assessment
    high_similarity_count = len([x for x in similar_results if x['similarity'] > 0.9])
    
    if high_similarity_count > 0:
        print(f"\n⚠️  Found {high_similarity_count} highly similar questions (similarity > 0.9)")
        print("   These may indicate potential data leakage")
        
        print("\nTop 5 most similar question pairs:")
        for i, pair in enumerate(similar_results[:5]):
            print(f"  {i+1}. Similarity: {pair['similarity']:.3f}")
            print(f"     Test:  \"{pair['test_question'][:80]}...\"")
            print(f"     Train: \"{pair['train_question'][:80]}...\"")
    else:
        print("✓ No highly similar questions found")
    
    # Category distribution assessment
    if category_results['only_in_test']:
        print(f"\n⚠️  Test set contains categories not in training set: {category_results['only_in_test']}")
        print("   This could affect model performance on these categories")
    else:
        print("✓ All test categories are represented in training set")
    
    # Overall assessment
    print("\n" + "="*60)
    print("OVERALL ASSESSMENT")
    print("="*60)
    
    if exact_results['overlap_count'] > 0:
        print("🚨 SEVERE DATA LEAKAGE DETECTED")
        print("   Recommendation: Remove duplicate questions from either train or test set")
    elif high_similarity_count > 10:
        print("⚠️  POTENTIAL DATA LEAKAGE")
        print("   Recommendation: Review highly similar questions and consider removal")
    else:
        print("✅ NO SIGNIFICANT DATA LEAKAGE DETECTED")
        print("   The datasets appear to be properly separated")
    
    # Statistics summary
    train_size = exact_results['train_unique_count']
    test_size = exact_results['test_unique_count']
    overlap_percentage = (exact_results['overlap_count'] / test_size * 100) if test_size > 0 else 0
    
    print(f"\nDataset Statistics:")
    print(f"  Training questions: {train_size:,}")
    print(f"  Test questions: {test_size:,}")
    print(f"  Exact overlaps: {exact_results['overlap_count']:,} ({overlap_percentage:.1f}% of test set)")
    print(f"  Highly similar pairs: {high_similarity_count:,}")

def main():
    """Main function to run the data leakage check."""
    print("🏛️  Ministry of Land (MoL) Dataset Validator")
    print("="*50)
    
    # Load datasets
    print("Loading datasets...")
    train_df = load_csv_data('gemma_train.csv')
    test_df = load_csv_data('gemma_test.csv')
    
    if train_df is None or test_df is None:
        print("Failed to load one or both datasets. Exiting.")
        return
    
    print(f"Train dataset shape: {train_df.shape}")
    print(f"Test dataset shape: {test_df.shape}")
    
    # Check for required columns
    if 'question' not in train_df.columns or 'question' not in test_df.columns:
        print("Error: 'question' column not found in one or both datasets")
        return
    
    # Perform checks
    exact_results = check_exact_duplicates(train_df, test_df)
    similar_results = check_similar_questions(train_df, test_df, similarity_threshold=0.8)
    category_results = check_category_distribution(train_df, test_df)
    
    # Generate comprehensive report
    generate_report(exact_results, similar_results, category_results)
    
    # Save detailed results to file
    print("\nSaving detailed results to 'data_leakage_report.txt'...")
    with open('data_leakage_report.txt', 'w', encoding='utf-8') as f:
        f.write("DETAILED DATA LEAKAGE REPORT\n")
        f.write("="*50 + "\n\n")
        
        f.write("EXACT DUPLICATES:\n")
        f.write("-"*30 + "\n")
        for i, dup in enumerate(exact_results['exact_duplicates']):
            f.write(f"{i+1}. Hash: {dup['hash']}\n")
            f.write(f"   Train: {dup['train_question']}\n")
            f.write(f"   Test:  {dup['test_question']}\n\n")
        
        f.write(f"\nHIGHLY SIMILAR QUESTIONS (top 50):\n")
        f.write("-"*30 + "\n")
        for i, pair in enumerate(similar_results[:50]):
            f.write(f"{i+1}. Similarity: {pair['similarity']:.3f}\n")
            f.write(f"   Train: {pair['train_question']}\n")
            f.write(f"   Test:  {pair['test_question']}\n\n")
    
    print("✓ Report saved successfully!")

if __name__ == "__main__":
    main()