#!/usr/bin/env python3
"""
Compare RAG Versions: V1 (question-level) vs V2 (tag-level) vs V3 (two-stage)
"""

import pandas as pd
from category_rag import CategoryRAG
from category_rag_v2 import CategoryRAGv2
from category_rag_v3 import CategoryRAGv3
from sentence_transformers import SentenceTransformer
from config_rag import config
import warnings
warnings.filterwarnings('ignore')


def compare_versions_for_category(category: str, model):
    """Compare all three versions for a specific category"""
    print("\n" + "=" * 70)
    print(f"COMPARING VERSIONS FOR {category}")
    print("=" * 70)

    results = {}

    # V1: Question-level
    print(f"\n[V1] Question-level RAG...")
    v1 = CategoryRAG(category=category, model=model, use_cache=False)
    v1_eval = v1.evaluate(use_test_set=True)
    results['v1'] = v1_eval

    # V2: Tag-level (averaged)
    print(f"\n[V2] Tag-level RAG (averaged embeddings)...")
    v2 = CategoryRAGv2(category=category, model=model, use_cache=False, use_learned_threshold=False)
    v2_eval = v2.evaluate(use_test_set=True)
    results['v2'] = v2_eval

    # V3: Two-stage reranking
    print(f"\n[V3] Two-stage reranking RAG...")
    v3 = CategoryRAGv3(category=category, model=model, use_cache=False, learn_threshold=False)
    v3_eval = v3.evaluate(use_test_set=True)
    results['v3'] = v3_eval

    # Print comparison
    print("\n" + "-" * 70)
    print(f"COMPARISON FOR {category}")
    print("-" * 70)
    print(f"{'Version':<15} {'Top-1':>10} {'Top-3':>10} {'Top-5':>10} {'Avg Conf':>10}")
    print("-" * 70)

    for version, res in results.items():
        print(f"{version.upper():<15} "
              f"{res['accuracy']:>9.2%} "
              f"{res['top3_accuracy']:>9.2%} "
              f"{res['top5_accuracy']:>9.2%} "
              f"{res['average_confidence']:>9.4f}")

    # Show improvements
    print("\n" + "-" * 70)
    print("IMPROVEMENTS vs V1")
    print("-" * 70)

    v1_top1 = results['v1']['accuracy']
    v1_top3 = results['v1']['top3_accuracy']

    print(f"V2 Top-1: {(results['v2']['accuracy'] - v1_top1)*100:+.2f}pp")
    print(f"V2 Top-3: {(results['v2']['top3_accuracy'] - v1_top3)*100:+.2f}pp")
    print(f"V3 Top-1: {(results['v3']['accuracy'] - v1_top1)*100:+.2f}pp")
    print(f"V3 Top-3: {(results['v3']['top3_accuracy'] - v1_top3)*100:+.2f}pp")

    return results


def main():
    """Run comprehensive comparison across all categories"""
    print("=" * 70)
    print("RAG VERSION COMPARISON: V1 vs V2 vs V3")
    print("=" * 70)

    # Load shared model
    print("\nLoading shared embedding model...")
    model = SentenceTransformer(
        config.MODEL_NAME,
        trust_remote_code=config.TRUST_REMOTE_CODE
    )
    print("✓ Model loaded")

    # Test categories
    categories = ['KHATIYAN', 'LDT', 'LSG', 'MUTATION']
    all_results = {}

    for category in categories:
        all_results[category] = compare_versions_for_category(category, model)

    # Overall summary
    print("\n" + "=" * 70)
    print("OVERALL SUMMARY (All Categories)")
    print("=" * 70)

    summary_data = []

    for category in categories:
        for version in ['v1', 'v2', 'v3']:
            res = all_results[category][version]
            summary_data.append({
                'Category': category,
                'Version': version.upper(),
                'Top-1': res['accuracy'],
                'Top-3': res['top3_accuracy'],
                'Top-5': res['top5_accuracy'],
                'Samples': res['total_samples']
            })

    df = pd.DataFrame(summary_data)

    # Print by version
    print("\n" + "-" * 70)
    print("BY VERSION")
    print("-" * 70)

    for version in ['V1', 'V2', 'V3']:
        version_df = df[df['Version'] == version]
        total_samples = version_df['Samples'].sum()
        weighted_top1 = (version_df['Top-1'] * version_df['Samples']).sum() / total_samples
        weighted_top3 = (version_df['Top-3'] * version_df['Samples']).sum() / total_samples
        weighted_top5 = (version_df['Top-5'] * version_df['Samples']).sum() / total_samples

        print(f"\n{version} (weighted average across {total_samples} test samples):")
        print(f"  Top-1 Accuracy: {weighted_top1:.2%}")
        print(f"  Top-3 Accuracy: {weighted_top3:.2%}")
        print(f"  Top-5 Accuracy: {weighted_top5:.2%}")

    # Best version per category
    print("\n" + "-" * 70)
    print("BEST VERSION PER CATEGORY (Top-1)")
    print("-" * 70)

    for category in categories:
        cat_results = {v: all_results[category][v]['accuracy']
                      for v in ['v1', 'v2', 'v3']}
        best_version = max(cat_results, key=cat_results.get)
        best_score = cat_results[best_version]

        print(f"{category:12} → {best_version.upper()} ({best_score:.2%})")

    # Detailed table
    print("\n" + "-" * 70)
    print("DETAILED COMPARISON TABLE")
    print("-" * 70)

    pivot = df.pivot_table(
        index='Category',
        columns='Version',
        values=['Top-1', 'Top-3', 'Top-5']
    )
    print(pivot.to_string())


if __name__ == "__main__":
    main()
