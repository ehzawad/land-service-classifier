#!/usr/bin/env python3
"""
Inference from input.txt to output.txt
Reads questions from input.txt, writes simple results to output.txt
"""

import csv
import warnings
warnings.filterwarnings('ignore')

from integrated_rag_pipeline import IntegratedRAGPipeline
from utils import load_tag_answers


def inference_from_input(input_file: str = "input.txt", output_file: str = "output.txt"):
    """
    Run inference on questions from input.txt
    Writes to output.txt: question, tag, answer
    """
    print("="*80)
    print("RAG PIPELINE: input.txt -> output.txt")
    print("="*80)
    
    # Load tag-answer mapping
    print("\n[1/3] Loading tag-answer mappings...")
    tag_to_answer = load_tag_answers("tag_answer.csv")
    print(f"   Loaded {len(tag_to_answer)} tag-answer pairs")
    
    # Initialize pipeline
    print("\n[2/3] Initializing RAG Pipeline...")
    pipeline = IntegratedRAGPipeline(
        classifier_model_dir="./gemma_model",
        use_cache=True
    )
    print("   Pipeline initialized")
    
    # Read questions from input.txt
    print(f"\n[3/3] Processing {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        questions = [line.strip() for line in f if line.strip()]
    
    print(f"   Found {len(questions)} questions")
    
    # Write results to output.txt
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        
        # Write header
        writer.writerow(['question', 'tag', 'answer'])
        
        # Process each question
        for idx, question in enumerate(questions, 1):
            # Get prediction
            result = pipeline.predict(question, top_k=1)
            
            predicted_tag = result['predicted_tag']
            
            # Get answer
            answer = tag_to_answer.get(predicted_tag, "No answer available")
            
            # Write to CSV
            writer.writerow([question, predicted_tag, answer])
            
            # Print to console
            print(f"   [{idx}] {question[:50]}... -> {predicted_tag}")
    
    print(f"\n   Saved to: {output_file}")
    print("\n" + "="*80)
    print(f"COMPLETE: {len(questions)} questions processed")
    print(f"Output: {output_file} (3 columns: question | tag | answer)")
    print("="*80)


if __name__ == "__main__":
    inference_from_input("input.txt")

