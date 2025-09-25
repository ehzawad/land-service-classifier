#!/usr/bin/env python3
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import csv
from gemma_stage1_classifier import GemmaStage1Classifier

CATEGORY_FULL_NAMES = {
    "KHATIYAN": "Khatian Services",
    "LDT": "Land Development Tax",
    "LSG": "Land Services Gateway",
    "MUTATION": "Mutation (Name Transfer)"
}

CATEGORY_ORDER = list(CATEGORY_FULL_NAMES.keys())


def to_full_name(label: str) -> str:
    """Return the human-readable name for a category code."""

    return CATEGORY_FULL_NAMES.get(label, label)

def generate_simple_analysis():
    """Generate simplified confusion analysis and visualizations"""

    print("Generating Simple Confusion Analysis")
    print("=" * 50)

    # Load model and test data
    print("Loading model and data...")
    classifier = GemmaStage1Classifier()
    classifier.load_model("./gemma_stage1_model")

    # Load test data
    test_questions, test_categories = [], []
    with open('gemma_test.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            test_questions.append(row['question'])
            test_categories.append(row['category'])

    print(f"Loaded {len(test_questions)} test samples")

    # Find misclassifications
    print("Finding misclassifications...")
    misclassifications = []
    all_predictions = []

    for question, true_category in zip(test_questions, test_categories):
        predicted_category, confidence = classifier.predict(question, return_confidence=True)
        all_predictions.append(predicted_category)

        if predicted_category != true_category:
            formatted_scores = {
                to_full_name(code): round(confidence[code], 3)
                for code in CATEGORY_ORDER
            }

            misclassifications.append({
                "correct_tag_code": true_category,
                "correct_tag": to_full_name(true_category),
                "predicted_tag_code": predicted_category,
                "predicted_tag": to_full_name(predicted_category),
                "probability_scores": {
                    code: round(confidence[code], 3)
                    for code in CATEGORY_ORDER
                },
                "probability_scores_full": formatted_scores
            })

    print(f"Found {len(misclassifications)} misclassifications")

    accuracy = accuracy_score(test_categories, all_predictions)
    report_dict = classification_report(
        test_categories,
        all_predictions,
        labels=CATEGORY_ORDER,
        target_names=[to_full_name(label) for label in CATEGORY_ORDER],
        output_dict=True,
        zero_division=0
    )

    def round_metrics(metrics):
        if isinstance(metrics, dict):
            return {key: round_metrics(value) for key, value in metrics.items()}
        if isinstance(metrics, (int, float)):
            return round(metrics, 3)
        return metrics

    rounded_report = round_metrics(report_dict)

    # Save simplified JSON
    simplified_results = {
        "total_misclassifications": len(misclassifications),
        "accuracy": round(accuracy, 3),
        "classification_report": rounded_report,
        "misclassifications": misclassifications
    }

    with open('simple_confusion_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(simplified_results, f, indent=2, ensure_ascii=False)

    print("Saved simple_confusion_analysis.json")

    # Generate confusion matrix visualization
    print("Generating confusion matrix visualization...")

    # Create confusion matrix
    labels = CATEGORY_ORDER
    readable_labels = [to_full_name(label) for label in labels]
    cm = confusion_matrix(test_categories, all_predictions, labels=labels)

    fig, (ax_counts, ax_normalized) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('EmbeddingGemma Stage 1: Bengali Land Service Classification Results',
                 fontsize=16, fontweight='bold')

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=readable_labels,
        yticklabels=readable_labels,
        ax=ax_counts
    )
    ax_counts.set_title('Confusion Matrix (Counts)', fontweight='bold')
    ax_counts.set_xlabel('Predicted Category')
    ax_counts.set_ylabel('True Category')

    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.3f',
        cmap='Greens',
        xticklabels=readable_labels,
        yticklabels=readable_labels,
        ax=ax_normalized
    )
    ax_normalized.set_title('Confusion Matrix (Normalized)', fontweight='bold')
    ax_normalized.set_xlabel('Predicted Category')
    ax_normalized.set_ylabel('True Category')

    plt.tight_layout()
    plt.savefig('confusion_matrix_analysis.png', dpi=300, bbox_inches='tight')

    print("Saved confusion_matrix_analysis.png")

    # Print summary
    readable_report_text = classification_report(
        test_categories,
        all_predictions,
        labels=CATEGORY_ORDER,
        target_names=[to_full_name(label) for label in CATEGORY_ORDER],
        digits=3,
        zero_division=0
    )

    print("\nSummary:")
    print(f"   Total samples: {len(test_questions)}")
    print(f"   Correct predictions: {len(test_questions) - len(misclassifications)}")
    print(f"   Misclassifications: {len(misclassifications)}")
    print(f"   Overall accuracy: {accuracy:.1%}")

    print("\nClassification Report:\n")
    print(readable_report_text)

    print("Misclassification Details:")
    for i, error in enumerate(misclassifications, 1):
        print(f"   {i}. {error['correct_tag']} -> {error['predicted_tag']}")
        readable_scores = error.get('probability_scores_full')
        if not readable_scores:
            readable_scores = {
                to_full_name(code): error['probability_scores'][code]
                for code in CATEGORY_ORDER
            }
        score_parts = []
        for code in CATEGORY_ORDER:
            label_full = to_full_name(code)
            score = readable_scores.get(label_full)
            if score is None:
                score = error['probability_scores'][code]
            score_parts.append(f"{label_full}={score:.3f}")
        print(f"      Scores: {', '.join(score_parts)}")

    print("\nFiles generated:")
    print("   - simple_confusion_analysis.json (simplified analysis)")
    print("   - confusion_matrix_analysis.png (counts and normalized heatmaps)")

if __name__ == "__main__":
    generate_simple_analysis()
