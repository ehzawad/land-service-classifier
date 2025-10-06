#!/usr/bin/env python3
"""
Comprehensive Evaluation of Integrated RAG Pipeline V3
Tests classification + category-specific two-stage reranking RAG on test sets
"""

import pandas as pd
import numpy as np
from integrated_rag_pipeline import IntegratedRAGPipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


class RAGPipelineEvaluator:
    """Evaluate the integrated RAG pipeline"""

    def __init__(self, pipeline: IntegratedRAGPipeline):
        self.pipeline = pipeline

    def evaluate_per_category_rag(self) -> dict:
        """
        Evaluate each category's RAG system independently on its test set
        This measures RAG performance assuming perfect classification
        """
        print("=" * 70)
        print("EVALUATING CATEGORY-SPECIFIC RAG SYSTEMS")
        print("=" * 70)

        category_results = {}

        for category, rag in self.pipeline.category_rags.items():
            print(f"\n{'='*70}")
            print(f"Evaluating {category} RAG")
            print(f"{'='*70}")

            # Evaluate on test set
            eval_results = rag.evaluate(use_test_set=True)

            category_results[category] = eval_results

            print(f"\n{category} Results:")
            print(f"  Test Samples: {eval_results['total_samples']}")
            print(f"  Top-1 Accuracy: {eval_results['accuracy']:.2%}")
            print(f"  Top-3 Accuracy: {eval_results['top3_accuracy']:.2%}")
            print(f"  Top-5 Accuracy: {eval_results['top5_accuracy']:.2%}")
            print(f"  Avg Confidence: {eval_results['average_confidence']:.4f}")
            print(f"  Threshold: {rag.confidence_threshold:.4f}")

        return category_results

    def evaluate_classification(self) -> dict:
        """
        Evaluate classification accuracy across all categories
        Tests how well the classifier routes queries to correct categories
        """
        print("\n" + "=" * 70)
        print("EVALUATING CLASSIFICATION ROUTING")
        print("=" * 70)

        all_predictions = []
        all_true_labels = []
        category_stats = defaultdict(lambda: {'correct': 0, 'total': 0})

        for category, rag in self.pipeline.category_rags.items():
            # Use test questions from this category
            test_questions = rag.test_questions

            print(f"\nProcessing {category}: {len(test_questions)} test samples")

            for question in test_questions:
                # Just classify (don't do RAG)
                pred_category, _ = self.pipeline.classifier.predict(
                    question,
                    return_confidence=True
                )

                all_predictions.append(pred_category)
                all_true_labels.append(category)

                if pred_category == category:
                    category_stats[category]['correct'] += 1
                category_stats[category]['total'] += 1

        # Overall metrics
        overall_accuracy = accuracy_score(all_true_labels, all_predictions)

        print("\n" + "=" * 70)
        print("CLASSIFICATION RESULTS")
        print("=" * 70)
        print(f"\nOverall Accuracy: {overall_accuracy:.4f}")

        print("\nPer-Category Accuracy:")
        for category in sorted(category_stats.keys()):
            stats = category_stats[category]
            acc = stats['correct'] / stats['total']
            print(f"  {category:12} {acc:.4f} ({stats['correct']}/{stats['total']})")

        print("\nClassification Report:")
        print(classification_report(
            all_true_labels,
            all_predictions,
            target_names=sorted(set(all_true_labels))
        ))

        return {
            'overall_accuracy': overall_accuracy,
            'category_stats': dict(category_stats),
            'predictions': all_predictions,
            'true_labels': all_true_labels
        }

    def evaluate_end_to_end(self, top_k: int = 3) -> dict:
        """
        Evaluate full pipeline end-to-end on test sets
        Tests classification + RAG together

        Args:
            top_k: Number of top similar questions to retrieve

        Returns:
            Comprehensive evaluation metrics
        """
        print("\n" + "=" * 70)
        print("END-TO-END PIPELINE EVALUATION")
        print("=" * 70)

        all_results = []
        category_breakdown = defaultdict(lambda: {
            'total': 0,
            'classification_correct': 0,
            'rag_top1_correct': 0,
            'rag_top3_correct': 0,
            'rag_top5_correct': 0,
            'e2e_top1_correct': 0,
            'e2e_top3_correct': 0
        })

        for true_category, rag in self.pipeline.category_rags.items():
            test_questions = rag.test_questions
            true_tags = rag.test_tags

            print(f"\nProcessing {true_category}: {len(test_questions)} test samples")

            for question, true_tag in zip(test_questions, true_tags):
                # Run full pipeline
                result = self.pipeline.predict(
                    question,
                    top_k=max(top_k, 5),
                    return_category_confidence=True
                )

                # Check correctness
                classification_correct = (result['predicted_category'] == true_category)

                # Check RAG accuracy (only if classification was correct)
                similar_tags = [q['tag'] for q in result['similar_questions']]
                rag_top1_correct = (similar_tags[0] == true_tag) if similar_tags else False
                rag_top3_correct = (true_tag in similar_tags[:3]) if len(similar_tags) >= 3 else False
                rag_top5_correct = (true_tag in similar_tags[:5]) if len(similar_tags) >= 5 else False

                # End-to-end correctness (both classification AND RAG must be correct)
                e2e_top1_correct = classification_correct and rag_top1_correct
                e2e_top3_correct = classification_correct and rag_top3_correct

                # Store result
                all_results.append({
                    'question': question,
                    'true_category': true_category,
                    'predicted_category': result['predicted_category'],
                    'true_tag': true_tag,
                    'predicted_tag': result['predicted_tag'],
                    'classification_correct': classification_correct,
                    'rag_top1_correct': rag_top1_correct,
                    'rag_top3_correct': rag_top3_correct,
                    'rag_top5_correct': rag_top5_correct,
                    'e2e_top1_correct': e2e_top1_correct,
                    'e2e_top3_correct': e2e_top3_correct,
                    'confidence': result['confidence']
                })

                # Update category breakdown
                stats = category_breakdown[true_category]
                stats['total'] += 1
                if classification_correct:
                    stats['classification_correct'] += 1
                if rag_top1_correct:
                    stats['rag_top1_correct'] += 1
                if rag_top3_correct:
                    stats['rag_top3_correct'] += 1
                if rag_top5_correct:
                    stats['rag_top5_correct'] += 1
                if e2e_top1_correct:
                    stats['e2e_top1_correct'] += 1
                if e2e_top3_correct:
                    stats['e2e_top3_correct'] += 1

        # Calculate overall metrics
        total = len(all_results)
        classification_acc = sum(r['classification_correct'] for r in all_results) / total
        rag_top1_acc = sum(r['rag_top1_correct'] for r in all_results) / total
        rag_top3_acc = sum(r['rag_top3_correct'] for r in all_results) / total
        rag_top5_acc = sum(r['rag_top5_correct'] for r in all_results) / total
        e2e_top1_acc = sum(r['e2e_top1_correct'] for r in all_results) / total
        e2e_top3_acc = sum(r['e2e_top3_correct'] for r in all_results) / total

        print("\n" + "=" * 70)
        print("END-TO-END RESULTS")
        print("=" * 70)
        print(f"\nTotal Test Samples: {total}")
        print(f"\nClassification Accuracy:  {classification_acc:.2%}")
        print(f"RAG Top-1 Accuracy:       {rag_top1_acc:.2%}")
        print(f"RAG Top-3 Accuracy:       {rag_top3_acc:.2%}")
        print(f"RAG Top-5 Accuracy:       {rag_top5_acc:.2%}")
        print(f"\n" + "-" * 70)
        print(f"End-to-End Top-1 Accuracy: {e2e_top1_acc:.2%}")
        print(f"End-to-End Top-3 Accuracy: {e2e_top3_acc:.2%}")

        # Per-category breakdown
        print("\n" + "=" * 70)
        print("PER-CATEGORY BREAKDOWN")
        print("=" * 70)
        print(f"\n{'Category':<12} {'Samples':>8} {'Classify':>10} {'RAG-T1':>10} "
              f"{'RAG-T3':>10} {'E2E-T1':>10} {'E2E-T3':>10}")
        print("-" * 70)

        for category in sorted(category_breakdown.keys()):
            stats = category_breakdown[category]
            total = stats['total']
            print(f"{category:<12} {total:>8} "
                  f"{stats['classification_correct']/total:>9.1%} "
                  f"{stats['rag_top1_correct']/total:>9.1%} "
                  f"{stats['rag_top3_correct']/total:>9.1%} "
                  f"{stats['e2e_top1_correct']/total:>9.1%} "
                  f"{stats['e2e_top3_correct']/total:>9.1%}")

        return {
            'classification_accuracy': classification_acc,
            'rag_top1_accuracy': rag_top1_acc,
            'rag_top3_accuracy': rag_top3_acc,
            'rag_top5_accuracy': rag_top5_acc,
            'e2e_top1_accuracy': e2e_top1_acc,
            'e2e_top3_accuracy': e2e_top3_acc,
            'total_samples': total,
            'category_breakdown': dict(category_breakdown),
            'detailed_results': all_results
        }

    def save_results(self, results: dict, output_file: str = "rag_pipeline_evaluation.json"):
        """Save evaluation results to JSON"""
        # Convert numpy types to native Python
        results_clean = {}
        for k, v in results.items():
            if isinstance(v, np.ndarray):
                results_clean[k] = v.tolist()
            elif isinstance(v, (np.integer, np.floating)):
                results_clean[k] = float(v)
            else:
                results_clean[k] = v

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results_clean, f, indent=2, ensure_ascii=False)

        print(f"\n💾 Results saved to {output_file}")


def main():
    """Run full RAG pipeline evaluation"""
    print("=" * 70)
    print("RAG PIPELINE COMPREHENSIVE EVALUATION")
    print("=" * 70)

    # Initialize pipeline
    print("\nInitializing pipeline...")
    pipeline = IntegratedRAGPipeline()

    # Create evaluator
    evaluator = RAGPipelineEvaluator(pipeline)

    # Run evaluations
    print("\n" + "=" * 70)
    print("STARTING EVALUATION")
    print("=" * 70)

    # 1. Evaluate category-specific RAG systems
    rag_results = evaluator.evaluate_per_category_rag()

    # 2. Evaluate classification
    classification_results = evaluator.evaluate_classification()

    # 3. End-to-end evaluation
    e2e_results = evaluator.evaluate_end_to_end(top_k=5)

    # Save results
    all_results = {
        'category_rag': rag_results,
        'classification': classification_results,
        'end_to_end': e2e_results
    }

    evaluator.save_results(all_results, "rag_pipeline_evaluation.json")

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
