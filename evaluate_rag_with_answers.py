#!/usr/bin/env python3
"""
Comprehensive RAG Pipeline Evaluation with Tag Answers
Evaluates all 4 categories with custom thresholds and shows answers
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

from integrated_rag_pipeline import IntegratedRAGPipeline
from config_rag import config

def load_tag_answers(tag_answer_file: str = "tag_answer.csv") -> Dict[str, str]:
    """Load tag-to-answer mappings"""
    df = pd.read_csv(tag_answer_file)
    return dict(zip(df['tag'], df['answer']))


def evaluate_category(pipeline: IntegratedRAGPipeline,
                      category: str,
                      test_file: str,
                      tag_to_answer: Dict[str, str],
                      custom_threshold: float = None,
                      show_samples: int = 5) -> Dict:
    """
    Evaluate RAG pipeline on a single category's test set
    
    Args:
        pipeline: Integrated RAG pipeline
        category: Category name (KHATIYAN, LDT, LSG, MUTATION)
        test_file: Path to test CSV file
        tag_to_answer: Tag-to-answer mapping dictionary
        custom_threshold: Optional custom similarity threshold
        show_samples: Number of sample predictions to show
    
    Returns:
        Dictionary with evaluation metrics
    """
    print(f"\n{'='*80}")
    print(f"EVALUATING: {category}")
    print(f"{'='*80}")
    
    # Load test data
    test_df = pd.read_csv(test_file)
    test_questions = test_df['question'].tolist()
    true_tags = test_df['tag'].tolist()
    
    print(f"Test samples: {len(test_questions)}")
    
    # Override threshold if provided
    original_threshold = pipeline.category_rags[category].confidence_threshold
    if custom_threshold is not None:
        pipeline.category_rags[category].confidence_threshold = custom_threshold
        print(f"Using custom threshold: {custom_threshold:.4f} (default: {original_threshold:.4f})")
    else:
        print(f"Using default threshold: {original_threshold:.4f}")
    
    # Evaluate
    predictions = []
    confidences = []
    correct = 0
    total = len(test_questions)
    
    # For showing sample predictions
    sample_results = []
    
    print(f"\nProcessing test samples...")
    for i, (question, true_tag) in enumerate(zip(test_questions, true_tags)):
        # Get prediction using the pipeline (it will route to correct category)
        result = pipeline.predict(question, top_k=1)
        
        predicted_tag = result['predicted_tag']
        confidence = result['confidence']
        
        predictions.append(predicted_tag)
        confidences.append(confidence)
        
        is_correct = (predicted_tag == true_tag)
        if is_correct:
            correct += 1
        
        # Store sample for display
        if len(sample_results) < show_samples:
            sample_results.append({
                'question': question,
                'true_tag': true_tag,
                'predicted_tag': predicted_tag,
                'confidence': confidence,
                'correct': is_correct,
                'predicted_answer': tag_to_answer.get(predicted_tag, "No answer available"),
                'true_answer': tag_to_answer.get(true_tag, "No answer available")
            })
        
        # Progress indicator
        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{total} samples...")
    
    # Calculate accuracy
    accuracy = correct / total
    avg_confidence = np.mean(confidences)
    
    # Display results
    print(f"\n{'─'*80}")
    print(f"RESULTS FOR {category}")
    print(f"{'─'*80}")
    print(f"Accuracy: {accuracy:.4f} ({correct}/{total})")
    print(f"Average Confidence: {avg_confidence:.4f}")
    print(f"Threshold: {pipeline.category_rags[category].confidence_threshold:.4f}")
    
    # Show sample predictions
    print(f"\n{'─'*80}")
    print(f"SAMPLE PREDICTIONS ({show_samples} examples)")
    print(f"{'─'*80}")
    
    for idx, sample in enumerate(sample_results, 1):
        status = "✅ CORRECT" if sample['correct'] else "❌ WRONG"
        print(f"\n[{idx}] {status}")
        print(f"Question: {sample['question'][:80]}...")
        print(f"True Tag: {sample['true_tag']}")
        print(f"Predicted Tag: {sample['predicted_tag']}")
        print(f"Confidence: {sample['confidence']:.4f}")
        print(f"Predicted Answer: {sample['predicted_answer'][:150]}...")
        if not sample['correct']:
            print(f"True Answer: {sample['true_answer'][:150]}...")
    
    # Restore original threshold
    if custom_threshold is not None:
        pipeline.category_rags[category].confidence_threshold = original_threshold
    
    return {
        'category': category,
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'avg_confidence': avg_confidence,
        'threshold': custom_threshold if custom_threshold is not None else original_threshold,
        'predictions': predictions,
        'true_labels': true_tags,
        'confidences': confidences
    }


def main():
    """Main evaluation script"""
    print("="*80)
    print("RAG PIPELINE EVALUATION WITH TAG ANSWERS")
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
    print("   ✓ Pipeline initialized")
    
    # Define custom thresholds for each category
    # LDT struggles, so we use a lower threshold
    custom_thresholds = {
        'KHATIYAN': None,  # Use default (0.78)
        'LDT': 0.70,       # Lower threshold for LDT
        'LSG': None,       # Use default (0.78)
        'MUTATION': None   # Use default (0.78)
    }
    
    print("\n[3/3] Evaluating categories...")
    print("\nCustom Thresholds:")
    for cat, thresh in custom_thresholds.items():
        if thresh is None:
            default = config.DEFAULT_CONFIDENCE_THRESHOLDS[cat]
            print(f"   {cat}: {default:.4f} (default)")
        else:
            print(f"   {cat}: {thresh:.4f} (custom)")
    
    # Evaluate each category
    results = {}
    
    for category in ['KHATIYAN', 'LDT', 'LSG', 'MUTATION']:
        test_file = f"complete_data/semantic-search-pipeline/{category}/{category.lower()}_test.csv"
        
        results[category] = evaluate_category(
            pipeline=pipeline,
            category=category,
            test_file=test_file,
            tag_to_answer=tag_to_answer,
            custom_threshold=custom_thresholds[category],
            show_samples=3  # Show 3 samples per category
        )
    
    # Calculate weighted average accuracy
    print(f"\n{'='*80}")
    print("OVERALL RESULTS - WEIGHTED AVERAGE")
    print(f"{'='*80}")
    
    total_samples = sum(r['total'] for r in results.values())
    total_correct = sum(r['correct'] for r in results.values())
    weighted_accuracy = total_correct / total_samples
    
    print(f"\nCategory-wise Accuracy:")
    print(f"{'─'*80}")
    print(f"{'Category':<15} {'Accuracy':<12} {'Correct/Total':<20} {'Threshold':<12}")
    print(f"{'─'*80}")
    
    for category, result in results.items():
        acc_str = f"{result['accuracy']:.4f}"
        count_str = f"{result['correct']}/{result['total']}"
        thresh_str = f"{result['threshold']:.4f}"
        print(f"{category:<15} {acc_str:<12} {count_str:<20} {thresh_str:<12}")
    
    print(f"{'─'*80}")
    print(f"{'WEIGHTED AVG':<15} {weighted_accuracy:.4f}     {total_correct}/{total_samples}")
    print(f"{'─'*80}")
    
    print(f"\nWeighted Average Accuracy: {weighted_accuracy:.4f} ({weighted_accuracy*100:.2f}%)")
    print(f"Total Test Samples: {total_samples}")
    print(f"Total Correct: {total_correct}")
    
    # Per-category statistics
    print(f"\n{'='*80}")
    print("DETAILED STATISTICS")
    print(f"{'='*80}")
    
    for category, result in results.items():
        print(f"\n{category}:")
        print(f"  Samples: {result['total']}")
        print(f"  Correct: {result['correct']}")
        print(f"  Accuracy: {result['accuracy']:.4f}")
        print(f"  Avg Confidence: {result['avg_confidence']:.4f}")
        print(f"  Threshold: {result['threshold']:.4f}")
        
        # Show confidence distribution
        confidences = result['confidences']
        print(f"  Confidence Stats:")
        print(f"    Min: {np.min(confidences):.4f}")
        print(f"    Max: {np.max(confidences):.4f}")
        print(f"    Median: {np.median(confidences):.4f}")
        print(f"    Std: {np.std(confidences):.4f}")
    
    print(f"\n{'='*80}")
    print("EVALUATION COMPLETE!")
    print(f"{'='*80}")
    
    # Save results to file
    output_file = "rag_evaluation_results_with_answers.json"
    print(f"\nSaving detailed results to: {output_file}")
    
    import json
    output_data = {
        'weighted_accuracy': float(weighted_accuracy),
        'total_samples': total_samples,
        'total_correct': total_correct,
        'per_category_results': {
            cat: {
                'accuracy': float(r['accuracy']),
                'correct': r['correct'],
                'total': r['total'],
                'avg_confidence': float(r['avg_confidence']),
                'threshold': float(r['threshold'])
            }
            for cat, r in results.items()
        },
        'custom_thresholds': {
            cat: float(thresh) if thresh is not None else float(config.DEFAULT_CONFIDENCE_THRESHOLDS[cat])
            for cat, thresh in custom_thresholds.items()
        }
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Results saved!")


if __name__ == "__main__":
    main()

