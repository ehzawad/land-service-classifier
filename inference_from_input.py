#!/usr/bin/env python3
"""
General Inference from input.txt
Output: Prints question, tag_name, answer (3 columns)
"""

import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from integrated_rag_pipeline import IntegratedRAGPipeline

def load_tag_answers(tag_answer_file: str = "tag_answer.csv"):
    """Load tag-to-answer mappings"""
    df = pd.read_csv(tag_answer_file)
    return dict(zip(df['tag'], df['answer']))


def inference_from_input(input_file: str = "input.txt"):
    """
    Run inference on questions from input.txt
    Output: question, tag_name, answer
    """
    print("="*80)
    print("RAG PIPELINE INFERENCE FROM INPUT.TXT")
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
    
    # Read questions from input.txt
    print(f"\n[3/3] Reading questions from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        questions = [line.strip() for line in f if line.strip()]
    
    print(f"   ✓ Loaded {len(questions)} questions")
    
    # Process and print results
    print("\n" + "="*80)
    print("INFERENCE RESULTS")
    print("="*80)
    print(f"\nFormat: question | tag_name | answer\n")
    print("-"*80)
    
    for idx, question in enumerate(questions, 1):
        # Get prediction
        result = pipeline.predict(question, top_k=1)
        
        predicted_tag = result['predicted_tag']
        confidence = result['confidence']
        predicted_category = result['predicted_category']
        
        # Get answer
        answer = tag_to_answer.get(predicted_tag, "No answer available")
        
        # Print results
        print(f"\n[Query {idx}]")
        print(f"Question: {question}")
        print(f"Tag Name: {predicted_tag}")
        print(f"Category: {predicted_category}")
        print(f"Confidence: {confidence:.4f}")
        print(f"Answer: {answer}")
        print("-"*80)
    
    print("\n" + "="*80)
    print("INFERENCE COMPLETE")
    print("="*80)


if __name__ == "__main__":
    inference_from_input("input.txt")

