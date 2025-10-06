#!/usr/bin/env python3
"""
Generate predictions with answers for all test queries
Output: Detailed predictions with Bengali answers to output.txt
"""

import pandas as pd
from pathlib import Path
from typing import Dict
import warnings
warnings.filterwarnings('ignore')

from integrated_rag_pipeline import IntegratedRAGPipeline

def load_tag_answers(tag_answer_file: str = "tag_answer.csv") -> Dict[str, str]:
    """Load tag-to-answer mappings"""
    df = pd.read_csv(tag_answer_file)
    return dict(zip(df['tag'], df['answer']))


def generate_predictions_to_file(output_file: str = "output.txt"):
    """
    Generate predictions for all test queries and write to output.txt
    """
    print("="*80)
    print("GENERATING PREDICTIONS WITH ANSWERS")
    print("="*80)
    
    # Load tag-answer mapping
    print("\n[1/3] Loading tag-answer mappings...")
    tag_to_answer = load_tag_answers("tag_answer.csv")
    print(f"   ✓ Loaded {len(tag_to_answer)} tag-answer pairs")
    
    # Initialize pipeline
    print("\n[2/3] Initializing RAG Pipeline...")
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
    
    print("\n[3/3] Generating predictions...")
    
    # Open output file
    with open(output_file, 'w', encoding='utf-8') as f:
        # Write header
        f.write("="*80 + "\n")
        f.write("RAG PIPELINE PREDICTIONS WITH ANSWERS\n")
        f.write("="*80 + "\n")
        f.write("\n")
        
        total_queries = 0
        total_correct = 0
        
        # Process each category
        for category, test_file in categories.items():
            print(f"\nProcessing {category}...")
            
            # Load test data
            test_df = pd.read_csv(test_file)
            test_questions = test_df['question'].tolist()
            true_tags = test_df['tag'].tolist()
            
            # Write category header
            f.write("\n" + "="*80 + "\n")
            f.write(f"CATEGORY: {category}\n")
            f.write("="*80 + "\n")
            f.write(f"Total Questions: {len(test_questions)}\n")
            f.write("\n")
            
            correct = 0
            
            # Process each query
            for idx, (question, true_tag) in enumerate(zip(test_questions, true_tags), 1):
                # Get prediction
                result = pipeline.predict(question, top_k=1)
                
                predicted_tag = result['predicted_tag']
                confidence = result['confidence']
                predicted_category = result['predicted_category']
                
                is_correct = (predicted_tag == true_tag)
                if is_correct:
                    correct += 1
                    total_correct += 1
                
                total_queries += 1
                
                # Get answers
                predicted_answer = tag_to_answer.get(predicted_tag, "No answer available")
                true_answer = tag_to_answer.get(true_tag, "No answer available")
                
                # Write to file
                status = "✓ CORRECT" if is_correct else "✗ WRONG"
                f.write(f"\n{'-'*80}\n")
                f.write(f"[{idx}/{len(test_questions)}] {status}\n")
                f.write(f"{'-'*80}\n")
                f.write(f"Question:\n  {question}\n\n")
                f.write(f"True Tag:\n  {true_tag}\n\n")
                f.write(f"Predicted Tag:\n  {predicted_tag}\n\n")
                f.write(f"Predicted Category:\n  {predicted_category}\n\n")
                f.write(f"Confidence Score:\n  {confidence:.4f}\n\n")
                f.write(f"Predicted Answer (Top-1):\n  {predicted_answer}\n\n")
                
                if not is_correct:
                    f.write(f"True Answer (for comparison):\n  {true_answer}\n\n")
                
                # Progress indicator
                if idx % 50 == 0:
                    print(f"  Processed {idx}/{len(test_questions)} queries...")
            
            # Category summary
            accuracy = correct / len(test_questions)
            f.write("\n" + "="*80 + "\n")
            f.write(f"{category} SUMMARY\n")
            f.write("="*80 + "\n")
            f.write(f"Accuracy: {accuracy:.4f} ({correct}/{len(test_questions)})\n")
            f.write("\n")
            
            print(f"  ✓ {category}: {accuracy:.4f} ({correct}/{len(test_questions)})")
        
        # Write overall summary
        overall_accuracy = total_correct / total_queries
        f.write("\n\n")
        f.write("="*80 + "\n")
        f.write("OVERALL SUMMARY\n")
        f.write("="*80 + "\n")
        f.write(f"Total Questions: {total_queries}\n")
        f.write(f"Total Correct: {total_correct}\n")
        f.write(f"Weighted Average Accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)\n")
        f.write("\n")
        f.write("="*80 + "\n")
        f.write("END OF PREDICTIONS\n")
        f.write("="*80 + "\n")
    
    print(f"\n{'='*80}")
    print(f"✓ Predictions saved to: {output_file}")
    print(f"{'='*80}")
    print(f"\nOverall Accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)")
    print(f"Total Queries: {total_queries}")
    print(f"Total Correct: {total_correct}")


if __name__ == "__main__":
    generate_predictions_to_file("output.txt")

