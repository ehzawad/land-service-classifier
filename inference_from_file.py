#!/usr/bin/env python3
"""
Inference Script: Process questions from input.txt
Outputs: Question, Category, Tag, Confidence, Similar Questions
"""

from integrated_rag_pipeline import IntegratedRAGPipeline
from pathlib import Path
import sys


def process_questions_from_file(
    input_file: str = "input.txt",
    output_file: str = "output.txt",
    top_k: int = 3
):
    """
    Process questions from input.txt and write results to output.txt

    Args:
        input_file: Path to input file (one question per line)
        output_file: Path to output file
        top_k: Number of similar questions to show
    """
    input_path = Path(input_file)

    if not input_path.exists():
        print(f"❌ Error: {input_file} not found!")
        print(f"\nPlease create {input_file} with one question per line.")
        print(f"\nExample {input_file}:")
        print("খতিয়ান কি?")
        print("ভূমি উন্নয়ন কর কিভাবে দেব?")
        print("নামজারির জন্য কি কি কাগজপত্র লাগবে?")
        sys.exit(1)

    # Read questions
    print(f"📖 Reading questions from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        questions = [line.strip() for line in f if line.strip()]

    if not questions:
        print(f"❌ Error: {input_file} is empty!")
        sys.exit(1)

    print(f"   Found {len(questions)} questions\n")

    # Initialize pipeline
    print("🚀 Initializing RAG Pipeline (V1 - Question-level)...")
    pipeline = IntegratedRAGPipeline()

    # Process questions
    print(f"\n{'='*70}")
    print(f"PROCESSING {len(questions)} QUESTIONS")
    print(f"{'='*70}\n")

    results = []

    for i, question in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] Processing: {question[:60]}...")

        # Get prediction
        result = pipeline.predict(question, top_k=top_k, return_category_confidence=True)

        results.append({
            'question': question,
            'result': result
        })

    # Write output file
    print(f"\n📝 Writing results to {output_file}...")

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("RAG PIPELINE INFERENCE RESULTS\n")
        f.write("=" * 80 + "\n")
        f.write(f"Total Questions: {len(questions)}\n")
        f.write(f"Pipeline: V1 (Question-level RAG)\n")
        f.write("=" * 80 + "\n\n")

        for i, item in enumerate(results, 1):
            question = item['question']
            result = item['result']

            f.write(f"{'='*80}\n")
            f.write(f"QUESTION #{i}\n")
            f.write(f"{'='*80}\n\n")

            f.write(f"Query: {question}\n\n")

            f.write(f"{'-'*80}\n")
            f.write(f"CLASSIFICATION\n")
            f.write(f"{'-'*80}\n")
            f.write(f"Predicted Category: {result['predicted_category']}\n\n")

            # Category confidence scores
            f.write("Category Confidence Scores:\n")
            for cat, score in sorted(result['category_confidence'].items(),
                                     key=lambda x: x[1], reverse=True):
                bar = "█" * int(score * 40)
                f.write(f"  {cat:12} {score:.4f} {bar}\n")

            f.write(f"\n{'-'*80}\n")
            f.write(f"RAG PREDICTION\n")
            f.write(f"{'-'*80}\n")
            f.write(f"Predicted Tag: {result['predicted_tag']}\n")
            f.write(f"Confidence: {result['confidence']:.4f}\n")
            f.write(f"Meets Threshold: {result['meets_threshold']}\n")

            # Answer placeholder
            f.write(f"\n{'-'*80}\n")
            f.write(f"ANSWER\n")
            f.write(f"{'-'*80}\n")
            f.write(f"[Answer for tag '{result['predicted_tag']}' not available]\n")
            f.write(f"[TODO: Add tag-to-answer mapping from tag_answer.csv]\n")

            # Similar questions
            f.write(f"\n{'-'*80}\n")
            f.write(f"TOP {len(result['similar_questions'])} SIMILAR QUESTIONS\n")
            f.write(f"{'-'*80}\n")

            for j, sim_q in enumerate(result['similar_questions'], 1):
                f.write(f"\n{j}. {sim_q['question']}\n")
                f.write(f"   Tag: {sim_q['tag']}\n")
                f.write(f"   Similarity: {sim_q['similarity']:.4f}\n")

            f.write(f"\n\n")

    print(f"   ✅ Results saved to {output_file}")

    # Print summary to console
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")

    category_counts = {}
    for item in results:
        cat = item['result']['predicted_category']
        category_counts[cat] = category_counts.get(cat, 0) + 1

    print(f"\nQuestions by Category:")
    for cat in sorted(category_counts.keys()):
        count = category_counts[cat]
        pct = count / len(results) * 100
        print(f"  {cat:12} {count:3d} questions ({pct:.1f}%)")

    # Average confidence
    avg_conf = sum(item['result']['confidence'] for item in results) / len(results)
    print(f"\nAverage Confidence: {avg_conf:.4f}")

    # Threshold pass rate
    pass_count = sum(1 for item in results if item['result']['meets_threshold'])
    pass_rate = pass_count / len(results) * 100
    print(f"Threshold Pass Rate: {pass_count}/{len(results)} ({pass_rate:.1f}%)")

    print(f"\n{'='*70}")
    print(f"✅ PROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"\nCheck {output_file} for detailed results!")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Process questions from input.txt using RAG pipeline"
    )
    parser.add_argument(
        "-i", "--input",
        default="input.txt",
        help="Input file path (default: input.txt)"
    )
    parser.add_argument(
        "-o", "--output",
        default="output.txt",
        help="Output file path (default: output.txt)"
    )
    parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=3,
        help="Number of similar questions to show (default: 3)"
    )

    args = parser.parse_args()

    process_questions_from_file(
        input_file=args.input,
        output_file=args.output,
        top_k=args.top_k
    )


if __name__ == "__main__":
    main()
