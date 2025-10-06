#!/usr/bin/env python3
"""
Evaluate RAG Pipeline on Test Files
Output: eval_output.txt with 4 columns (question, predicted_tag, actual_tag, top-1_similarity)
"""

import pandas as pd
import csv
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from integrated_rag_pipeline import IntegratedRAGPipeline

def load_tag_answers(tag_answer_file: str = "tag_answer.csv"):
    """Load tag-to-answer mappings"""
    df = pd.read_csv(tag_answer_file)
    return dict(zip(df['tag'], df['answer']))


def evaluate_and_save_csv(output_file: str = "eval_output.txt"):
    """
    Evaluate all test sets and save to CSV with 4 columns
    """
    print("="*80)
    print("EVALUATING RAG PIPELINE - CSV OUTPUT")
    print("="*80)
    
    # Initialize pipeline
    print("\n[1/2] Initializing RAG Pipeline...")
    pipeline = IntegratedRAGPipeline(
        classifier_model_dir="./gemma_model",
        use_cache=True
    )
    
    # Set custom thresholds (lower for LDT)
    pipeline.category_rags['LDT'].confidence_threshold = 0.70
    print("   ✓ Pipeline initialized (LDT threshold: 0.70)")
    
    # Categories and their test files
    categories = {
        'KHATIYAN': 'complete_data/semantic-search-pipeline/KHATIYAN/khatiyan_test.csv',
        'LDT': 'complete_data/semantic-search-pipeline/LDT/ldt_test.csv',
        'LSG': 'complete_data/semantic-search-pipeline/LSG/lsg_test.csv',
        'MUTATION': 'complete_data/semantic-search-pipeline/MUTATION/mutation_test.csv'
    }
    
    print("\n[2/2] Processing test files and generating CSV...")
    
    # Open output file
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        
        # Write header
        writer.writerow(['question', 'predicted_tag', 'actual_tag', 'top-1_similarity', 'correct'])
        
        total_queries = 0
        total_correct = 0
        
        # Process each category
        for category, test_file in categories.items():
            print(f"\nProcessing {category}...")
            
            # Load test data
            test_df = pd.read_csv(test_file)
            test_questions = test_df['question'].tolist()
            true_tags = test_df['tag'].tolist()
            
            correct = 0
            
            # Process each query
            for idx, (question, true_tag) in enumerate(zip(test_questions, true_tags), 1):
                # Get prediction
                result = pipeline.predict(question, top_k=1)
                
                predicted_tag = result['predicted_tag']
                confidence = result['confidence']
                
                is_correct = (predicted_tag == true_tag)
                if is_correct:
                    correct += 1
                    total_correct += 1
                
                total_queries += 1
                
                # Write to CSV with correctness indicator
                correctness = "✓" if is_correct else "✗"
                writer.writerow([
                    question,
                    predicted_tag,
                    true_tag,
                    f"{confidence:.4f}",
                    correctness
                ])
                
                # Progress indicator
                if idx % 50 == 0:
                    print(f"  Processed {idx}/{len(test_questions)} queries...")
            
            # Category summary
            accuracy = correct / len(test_questions)
            print(f"  ✓ {category}: {accuracy:.4f} ({correct}/{len(test_questions)})")
    
    # Overall summary
    overall_accuracy = total_correct / total_queries
    print(f"\n{'='*80}")
    print(f"✓ CSV saved to: {output_file}")
    print(f"{'='*80}")
    print(f"\nOverall Results:")
    print(f"  Total Queries: {total_queries}")
    print(f"  Total Correct: {total_correct}")
    print(f"  Accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)")
    print(f"\nFormat: question | predicted_tag | actual_tag | top-1_similarity | correct")


if __name__ == "__main__":
    evaluate_and_save_csv("eval_output.txt")

