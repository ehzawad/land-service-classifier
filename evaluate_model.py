#!/usr/bin/env python3
"""
Evaluation script for EmbeddingGemma Classifier
Generates comprehensive metrics, confusion matrix, and misclassification analysis
"""

import numpy as np
import json
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, log_loss,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from gemma_classifier import GemmaClassifier

def evaluate_model(model_dir: str = "./gemma_model", test_file: str = "mol_test_dataset.csv"):
    """Comprehensive model evaluation"""
    print("=" * 65)
    print("Evaluating EmbeddingGemma Classifier")
    print("=" * 65)

    # Load model
    print(f"\nLoading model from {model_dir}...")
    classifier = GemmaClassifier()
    classifier.load_model(model_dir)

    # Load test data
    print(f"\nLoading test data from {test_file}...")
    test_questions, test_categories = classifier.load_dataset(test_file)

    # Generate embeddings
    print("\nGenerating embeddings for test data...")
    X_test = classifier.encode_with_normalization(test_questions)
    y_test = np.array([classifier.label2id[cat] for cat in test_categories])

    # Predictions
    print("Making predictions...")
    y_pred = classifier.calibrated_pipeline.predict(X_test)
    y_pred_proba = classifier.calibrated_pipeline.predict_proba(X_test)

    # Calculate metrics
    print("\nCalculating metrics...")
    accuracy = accuracy_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')

    try:
        calibration_log_loss = log_loss(y_test, y_pred_proba)
    except (ValueError, RuntimeError) as e:
        print(f"Warning: Could not compute log loss: {e}")
        calibration_log_loss = float('inf')

    # Classification report
    report = classification_report(
        y_test, y_pred,
        labels=list(classifier.id2label.keys()),
        target_names=list(classifier.category_full_names.values()),
        output_dict=True,
        zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=list(classifier.id2label.keys()))
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # Misclassifications
    misclassifications = []
    for i, (question, true_cat, pred_cat) in enumerate(zip(test_questions, test_categories,
                                                          [classifier.id2label[p] for p in y_pred])):
        if true_cat != pred_cat:
            proba_dict = {classifier.id2label[j]: float(y_pred_proba[i][j])
                         for j in range(len(classifier.id2label))}

            misclassifications.append({
                "question": question,
                "true_category": true_cat,
                "predicted_category": pred_cat,
                "probabilities": proba_dict
            })

    results = {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "calibration_log_loss": float(calibration_log_loss),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_normalized.tolist(),
        "misclassifications": misclassifications,
        "total_samples": len(test_questions),
        "misclassified_samples": len(misclassifications)
    }

    # Print summary
    print("\n" + "=" * 65)
    print("EVALUATION RESULTS")
    print("=" * 65)
    print(f"Total samples: {len(test_questions)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"Calibration Log Loss: {calibration_log_loss:.4f}")
    print(f"Misclassifications: {len(misclassifications)}")

    # Create visualizations
    create_confusion_matrix_visualization(classifier, cm, cm_normalized, model_dir)

    # Print misclassification details
    print_misclassification_details(classifier, misclassifications)

    # Save results
    save_results(results, model_dir)

    print("\n" + "=" * 65)
    print("Evaluation complete")
    print("=" * 65)

def create_confusion_matrix_visualization(classifier, cm, cm_normalized, output_dir):
    """Create confusion matrix visualizations"""
    print("\nGenerating confusion matrix visualization...")

    fig, (ax_counts, ax_normalized) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('EmbeddingGemma: Bengali Land Service Classification',
                 fontsize=16, fontweight='bold')

    labels = list(classifier.category_full_names.values())

    # Raw counts
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        ax=ax_counts
    )
    ax_counts.set_title('Confusion Matrix (Counts)', fontweight='bold')
    ax_counts.set_xlabel('Predicted Category')
    ax_counts.set_ylabel('True Category')

    # Normalized
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.3f',
        cmap='Greens',
        xticklabels=labels,
        yticklabels=labels,
        ax=ax_normalized
    )
    ax_normalized.set_title('Confusion Matrix (Normalized)', fontweight='bold')
    ax_normalized.set_xlabel('Predicted Category')
    ax_normalized.set_ylabel('True Category')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/confusion_matrix_analysis.png', dpi=300, bbox_inches='tight')
    print(f"   Saved: {output_dir}/confusion_matrix_analysis.png")

def print_misclassification_details(classifier, misclassifications):
    """Print detailed misclassification analysis"""
    if not misclassifications:
        print("\n[OK] No misclassifications!")
        return

    print("\n" + "-" * 65)
    print("MISCLASSIFICATION DETAILS")
    print("-" * 65)

    for i, error in enumerate(misclassifications, 1):
        true_name = classifier.category_full_names[error['true_category']]
        pred_name = classifier.category_full_names[error['predicted_category']]

        print(f"\n{i}. PREDICTED: {pred_name} | CORRECT: {true_name}")
        print(f"   Question: {error['question']}")

        # Format probability scores
        probs = error['probabilities']
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)

        pred_score = probs[error['predicted_category']]
        true_score = probs[error['true_category']]
        margin = pred_score - true_score

        print(f"   Predicted: {pred_name} ({pred_score:.3f}) | Correct: {true_name} ({true_score:.3f}) | Margin: {margin:+.3f}")
        print(f"   All scores: " + ", ".join([f"{classifier.category_full_names[k]}={v:.3f}" for k, v in sorted_probs]))

def save_results(results, output_dir):
    """Save evaluation results"""
    print("\nSaving results...")

    # Full results
    with open(f'{output_dir}/evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"   Saved: {output_dir}/evaluation_results.json")

    # Simplified results
    simplified_results = {
        "total_misclassifications": len(results["misclassifications"]),
        "accuracy": results["accuracy"],
        "classification_report": results["classification_report"],
        "misclassifications": results["misclassifications"]
    }

    with open(f'{output_dir}/simple_confusion_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(simplified_results, f, indent=2, ensure_ascii=False)
    print(f"   Saved: {output_dir}/simple_confusion_analysis.json")

def main():
    """Main evaluation function"""
    import os

    model_dir = "./gemma_model"
    test_file = "mol_test_dataset.csv"

    if not os.path.exists(model_dir):
        print(f"Model directory not found: {model_dir}")
        print("Run gemma_classifier.py first to train the model.")
        return

    if not os.path.exists(test_file):
        print(f"Test dataset not found: {test_file}")
        return

    evaluate_model(model_dir, test_file)

if __name__ == "__main__":
    main()