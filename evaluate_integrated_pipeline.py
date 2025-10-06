#!/usr/bin/env python3
"""
Evaluate Integrated Pipeline on Test Data
Tests classification accuracy + tag prediction accuracy
"""

import pandas as pd
import numpy as np
from integrated_pipeline import IntegratedQAPipeline
from sklearn.metrics import classification_report, accuracy_score
from collections import defaultdict
import json
import warnings
warnings.filterwarnings('ignore')


class PipelineEvaluator:
    """Evaluate the integrated pipeline"""

    def __init__(self, pipeline: IntegratedQAPipeline):
        self.pipeline = pipeline

    def load_category_test_data(self, category: str):
        """Load test data for a specific category"""
        category_lower = category.lower()

        if category == 'KHATIYAN':
            filepath = f"complete_data/semantic-search-pipeline/{category}/khatiyan_test.csv"
        else:
            filepath = f"complete_data/semantic-search-pipeline/{category}/{category_lower}_test.csv"

        df = pd.read_csv(filepath)
        return df['question'].tolist(), df['tag'].tolist()

    def evaluate_classification(self):
        """Evaluate classification accuracy across all categories"""
        print("=" * 70)
        print("EVALUATING CLASSIFICATION ACCURACY")
        print("=" * 70)

        all_predictions = []
        all_true_labels = []
        category_stats = defaultdict(lambda: {'correct': 0, 'total': 0})

        for category in self.pipeline.classifier.id2label.values():
            questions, true_tags = self.load_category_test_data(category)

            print(f"\nProcessing {category}: {len(questions)} samples")

            for question in questions:
                pred_category, _ = self.pipeline.classifier.predict(
                    question,
                    return_confidence=True
                )

                all_predictions.append(pred_category)
                all_true_labels.append(category)

                if pred_category == category:
                    category_stats[category]['correct'] += 1
                category_stats[category]['total'] += 1

        # Overall classification metrics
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

    def evaluate_tag_prediction(self, top_k: int = 3):
        """Evaluate tag prediction accuracy (within correct category)"""
        print("\n" + "=" * 70)
        print(f"EVALUATING TAG PREDICTION (Top-{top_k} Accuracy)")
        print("=" * 70)

        category_results = {}

        for category in self.pipeline.classifier.id2label.values():
            questions, true_tags = self.load_category_test_data(category)

            print(f"\nProcessing {category}: {len(questions)} samples")

            top1_correct = 0
            top3_correct = 0
            top5_correct = 0

            for question, true_tag in zip(questions, true_tags):
                # Search within correct category
                results = self.pipeline.search_engine.search(
                    question,
                    category=category,
                    top_k=max(top_k, 5)
                )

                predicted_tags = [r['tag'] for r in results]

                # Check top-k accuracy
                if true_tag in predicted_tags[:1]:
                    top1_correct += 1
                if true_tag in predicted_tags[:3]:
                    top3_correct += 1
                if true_tag in predicted_tags[:5]:
                    top5_correct += 1

            total = len(questions)
            category_results[category] = {
                'top1_accuracy': top1_correct / total,
                'top3_accuracy': top3_correct / total,
                'top5_accuracy': top5_correct / total,
                'total_samples': total
            }

        # Print results
        print("\n" + "=" * 70)
        print("TAG PREDICTION RESULTS (Within Correct Category)")
        print("=" * 70)

        overall_top1 = []
        overall_top3 = []
        overall_top5 = []

        print(f"\n{'Category':<12} {'Top-1':>8} {'Top-3':>8} {'Top-5':>8} {'Samples':>8}")
        print("-" * 70)

        for category in sorted(category_results.keys()):
            res = category_results[category]
            print(f"{category:<12} {res['top1_accuracy']:>8.4f} {res['top3_accuracy']:>8.4f} "
                  f"{res['top5_accuracy']:>8.4f} {res['total_samples']:>8}")

            overall_top1.extend([res['top1_accuracy']] * res['total_samples'])
            overall_top3.extend([res['top3_accuracy']] * res['total_samples'])
            overall_top5.extend([res['top5_accuracy']] * res['total_samples'])

        print("-" * 70)
        print(f"{'OVERALL':<12} {np.mean(overall_top1):>8.4f} {np.mean(overall_top3):>8.4f} "
              f"{np.mean(overall_top5):>8.4f} {len(overall_top1):>8}")

        return category_results

    def evaluate_end_to_end(self, top_k: int = 3):
        """
        Evaluate full pipeline end-to-end:
        1. Classification correctness
        2. Tag prediction accuracy (given correct classification)
        """
        print("\n" + "=" * 70)
        print(f"END-TO-END PIPELINE EVALUATION")
        print("=" * 70)

        all_results = []

        for category in self.pipeline.classifier.id2label.values():
            questions, true_tags = self.load_category_test_data(category)

            print(f"\nProcessing {category}: {len(questions)} samples")

            for question, true_tag in zip(questions, true_tags):
                # Run full pipeline
                result = self.pipeline.predict(
                    question,
                    top_k=top_k,
                    return_category_confidence=True
                )

                # Check correctness
                classification_correct = (result['predicted_category'] == category)
                tag_in_top1 = (result['top_results'][0]['tag'] == true_tag) if result['top_results'] else False
                tag_in_topk = any(r['tag'] == true_tag for r in result['top_results'])

                all_results.append({
                    'question': question,
                    'true_category': category,
                    'predicted_category': result['predicted_category'],
                    'true_tag': true_tag,
                    'predicted_tag': result['best_tag'],
                    'classification_correct': classification_correct,
                    'tag_top1_correct': tag_in_top1,
                    'tag_topk_correct': tag_in_topk,
                    'similarity_score': result['best_score']
                })

        # Calculate metrics
        total = len(all_results)
        classification_acc = sum(r['classification_correct'] for r in all_results) / total
        tag_top1_acc = sum(r['tag_top1_correct'] for r in all_results) / total
        tag_topk_acc = sum(r['tag_topk_correct'] for r in all_results) / total

        # End-to-end accuracy (both classification and tag correct)
        e2e_top1_acc = sum(r['classification_correct'] and r['tag_top1_correct'] for r in all_results) / total
        e2e_topk_acc = sum(r['classification_correct'] and r['tag_topk_correct'] for r in all_results) / total

        print("\n" + "=" * 70)
        print("END-TO-END RESULTS")
        print("=" * 70)
        print(f"\nTotal Test Samples: {total}")
        print(f"\nClassification Accuracy:  {classification_acc:.4f}")
        print(f"Tag Top-1 Accuracy:       {tag_top1_acc:.4f}")
        print(f"Tag Top-{top_k} Accuracy:       {tag_topk_acc:.4f}")
        print(f"\n" + "-" * 70)
        print(f"End-to-End Top-1 Accuracy: {e2e_top1_acc:.4f}")
        print(f"End-to-End Top-{top_k} Accuracy: {e2e_topk_acc:.4f}")

        return {
            'classification_accuracy': classification_acc,
            'tag_top1_accuracy': tag_top1_acc,
            'tag_topk_accuracy': tag_topk_acc,
            'e2e_top1_accuracy': e2e_top1_acc,
            'e2e_topk_accuracy': e2e_topk_acc,
            'total_samples': total,
            'detailed_results': all_results
        }

    def save_results(self, results: dict, output_file: str = "pipeline_evaluation_results.json"):
        """Save evaluation results to JSON"""
        # Convert numpy types to native Python types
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

        print(f"\nResults saved to {output_file}")


def main():
    """Run full evaluation"""
    print("=" * 70)
    print("INTEGRATED PIPELINE EVALUATION")
    print("=" * 70)

    # Initialize pipeline
    print("\nInitializing pipeline...")
    pipeline = IntegratedQAPipeline()

    # Create evaluator
    evaluator = PipelineEvaluator(pipeline)

    # Run evaluations
    print("\n" + "=" * 70)
    print("STARTING EVALUATION")
    print("=" * 70)

    # 1. Classification evaluation
    classification_results = evaluator.evaluate_classification()

    # 2. Tag prediction evaluation (within correct category)
    tag_results = evaluator.evaluate_tag_prediction(top_k=3)

    # 3. End-to-end evaluation
    e2e_results = evaluator.evaluate_end_to_end(top_k=3)

    # Save results
    all_results = {
        'classification': classification_results,
        'tag_prediction': tag_results,
        'end_to_end': e2e_results
    }

    evaluator.save_results(all_results, "pipeline_evaluation_results.json")

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
