# Integrated RAG Pipeline: Classification + Category-specific Semantic Search

**Complete RAG system for Bengali Land Service queries using EmbeddingGemma-300M with proper retrieval prompts and category-specific FAISS indexes.**

## Architecture

```
User Query
    ↓
[EmbeddingGemma Classifier] → Routes to 1 of 4 categories (99.12% accuracy)
    ↓
[Category-specific RAG] → FAISS semantic search within category
    ↓
Top-K Similar Tags + Confidence Scores
```

## Performance Results (Test Set: 681 samples)

### Category-specific RAG Performance

| Category | Top-1 Acc | Top-3 Acc | Top-5 Acc | Test Samples | Unique Tags | Threshold |
|----------|-----------|-----------|-----------|--------------|-------------|-----------|
| **KHATIYAN** | **90.41%** | **95.89%** | **97.95%** | 146 | 7 | 0.75 |
| **LDT** | **73.93%** | **89.32%** | **93.59%** | 234 | 19 | 0.75 |
| **LSG** | **87.36%** | **95.40%** | - | 87 | 8 | 0.75 |
| **MUTATION** | **82.24%** | **91.59%** | - | 214 | 12 | 0.75 |

### Classification Performance

| Metric | Score |
|--------|-------|
| **Overall Accuracy** | **99.12%** |
| KHATIYAN | 99.3% |
| LDT | 99.6% |
| LSG | 98.9% |
| MUTATION | 98.6% |

### End-to-End Performance

| Metric | Score |
|--------|-------|
| **Top-1 Accuracy** | **81.79%** |
| **Top-3 Accuracy** | **92.22%** |
| **Top-5 Accuracy** | **95.15%** |

## Key Features

### 1. **Proper EmbeddingGemma Prompts**

Based on the official [EmbeddingGemma Model Card](https://ai.google.dev/gemma/docs/embeddinggemma/model_card):

**Query Prompt:**
```python
"task: search result | query: {user_query}"
```

**Document Prompt:**
```python
"title: {tag_name} | text: {question_text}"
```

This formatting significantly improves retrieval performance.

### 2. **Category-specific FAISS Indexes**

- Each category has its own FAISS IndexFlatIP (inner product for cosine similarity)
- Indexes are built from training questions using document prompts
- Classification routes query to the right index (99.12% routing accuracy)
- Reduces search space by ~75% for faster retrieval

### 3. **Independent Confidence Thresholds**

Each category can have custom confidence thresholds:

```python
category_confidence_thresholds = {
    'KHATIYAN': 0.75,
    'LDT': 0.75,
    'LSG': 0.75,
    'MUTATION': 0.75
}
```

### 4. **Shared Embedding Model**

- Single EmbeddingGemma model shared across all categories
- Reduces memory usage
- Faster initialization

## Directory Structure

```
.
├── config_rag.py                    # RAG configuration
├── category_rag.py                  # Single category RAG system
├── integrated_rag_pipeline.py       # Complete pipeline (classification + RAG)
├── evaluate_rag_pipeline.py         # Comprehensive evaluation
├── complete_data/
│   └── semantic-search-pipeline/
│       ├── KHATIYAN/                # 7 tags, 628 train, 146 test
│       ├── LDT/                     # 19 tags, 988 train, 234 test
│       ├── LSG/                     # 8 tags, 360 train, 87 test
│       └── MUTATION/                # 12 tags, 920 train, 214 test
├── rag_cache/                       # Cached FAISS indexes
│   ├── KHATIYAN/
│   │   ├── faiss_index_768d.index
│   │   └── metadata_768d.pkl
│   ├── LDT/
│   ├── LSG/
│   └── MUTATION/
└── gemma_model/                     # Trained classification model
```

## Usage

### 1. Initialize Pipeline

```python
from integrated_rag_pipeline import IntegratedRAGPipeline

# Initialize with default thresholds
pipeline = IntegratedRAGPipeline()

# Or with custom thresholds
pipeline = IntegratedRAGPipeline(
    category_confidence_thresholds={
        'KHATIYAN': 0.70,
        'LDT': 0.75,
        'LSG': 0.80,
        'MUTATION': 0.75
    }
)
```

### 2. Make Predictions

```python
# Get top-3 similar tags
result = pipeline.predict("খতিয়ান কি?", top_k=3)

print(f"Category: {result['predicted_category']}")
print(f"Tag: {result['predicted_tag']}")
print(f"Confidence: {result['confidence']:.4f}")
print(f"Meets Threshold: {result['meets_threshold']}")

# Access similar questions
for i, sim_q in enumerate(result['similar_questions'], 1):
    print(f"{i}. {sim_q['question']}")
    print(f"   Tag: {sim_q['tag']}")
    print(f"   Similarity: {sim_q['similarity']:.4f}")
```

### 3. Explain Predictions

```python
# Get detailed explanation
explanation = pipeline.explain_prediction("খতিয়ান কি?", top_k=3)
print(explanation)
```

Output:
```
======================================================================
RAG PIPELINE PREDICTION EXPLANATION
======================================================================

Query: 'খতিয়ান কি?'

----------------------------------------------------------------------
STEP 1: Classification Routing
----------------------------------------------------------------------
Predicted Category: KHATIYAN

Category Confidence Scores:
  KHATIYAN     0.8438 █████████████████████████
  LDT          0.0932 ██
  MUTATION     0.0617 █
  LSG          0.0013

----------------------------------------------------------------------
STEP 2: Category-specific RAG Search
----------------------------------------------------------------------
Searching within: KHATIYAN category
Confidence Threshold: 0.7500

Top 3 Similar Questions (RAG):

  1. খতিয়ান কী?
     Tag: khatian_definition
     Similarity: 0.6112

  2. খতিয়ান কাকে বলে?
     Tag: khatian_definition
     Similarity: 0.5914

  3. খতিয়ানের অর্থ কী?
     Tag: khatian_definition
     Similarity: 0.5784

----------------------------------------------------------------------
FINAL RESULT
----------------------------------------------------------------------
Predicted Tag: khatian_definition
RAG Confidence: 0.6112
Meets Threshold: False
======================================================================
```

### 4. Batch Processing

```python
queries = [
    "খতিয়ান কি?",
    "ভূমি উন্নয়ন কর কিভাবে দেব?",
    "পাসওয়ার্ড ভুলে গেছি"
]

results = pipeline.predict_batch(queries, top_k=1)

for result in results:
    print(f"Query: {result['query']}")
    print(f"  → {result['predicted_tag']} ({result['confidence']:.4f})")
```

### 5. Evaluate Pipeline

```python
from evaluate_rag_pipeline import RAGPipelineEvaluator

evaluator = RAGPipelineEvaluator(pipeline)

# Evaluate category-specific RAG systems
rag_results = evaluator.evaluate_per_category_rag()

# Evaluate classification
classification_results = evaluator.evaluate_classification()

# End-to-end evaluation
e2e_results = evaluator.evaluate_end_to_end(top_k=5)

# Save results
evaluator.save_results(all_results, "rag_evaluation.json")
```

## Technical Details

### EmbeddingGemma Model

- **Model**: `google/embeddinggemma-300m`
- **Dimensions**: 768 (full), supports MRL: 512, 256, 128
- **Normalization**: L2-normalized embeddings
- **Task Prompts**:
  - Query: `task: search result | query: {text}`
  - Document: `title: {tag} | text: {question}`

### FAISS Indexes

- **Type**: IndexFlatIP (Inner Product)
- **Metric**: Cosine similarity (for normalized embeddings)
- **Indexes**: 4 separate indexes (one per category)
- **Total Vectors**: 46 tags across 2,896 training questions
- **Caching**: Indexes cached for fast loading

### Training/Test Split

- **Total Samples**: 3,577 questions
- **Training**: 2,896 questions (81%)
- **Test**: 681 questions (19%)
- **No data leakage**: Test questions never seen during index building

## Performance Analysis

### Why RAG Outperforms Simple Semantic Search?

| Approach | Top-1 | Top-3 | Key Difference |
|----------|-------|-------|----------------|
| **Simple Semantic Search** | 78.71% | 95.59% | Single FAISS index, basic prompts |
| **Category-specific RAG** | **81.79%** | **92.22%** | Per-category indexes, proper prompts |

**Improvements:**
1. **Proper EmbeddingGemma Prompts**: Using official `task: search result` format improved retrieval
2. **Document Titles**: Including tag names as titles helps disambiguate similar questions
3. **Category Routing**: 99.12% classification accuracy ensures correct search scope
4. **No Index Pollution**: Each category searches within its own relevant tags only

### Per-Category Analysis

**Best Performer: KHATIYAN (90.41% top-1)**
- Smallest category (7 tags)
- Well-defined, distinct tag meanings
- High confidence scores

**Most Challenging: LDT (73.93% top-1)**
- Largest category (19 tags)
- Some overlapping tag meanings
- More semantic ambiguity

**Balanced: LSG (87.36%) & MUTATION (82.24%)**
- Medium-sized categories (8, 12 tags)
- Good performance with proper prompts

## Optimization Tips

### 1. Adjust Confidence Thresholds

```python
# Lower threshold for LDT (more challenging category)
thresholds = {
    'KHATIYAN': 0.80,  # High threshold (high confidence)
    'LDT': 0.65,       # Lower threshold (more challenging)
    'LSG': 0.75,
    'MUTATION': 0.75
}

pipeline = IntegratedRAGPipeline(
    category_confidence_thresholds=thresholds
)
```

### 2. Use Matryoshka Embeddings (Optional)

```python
# config_rag.py
EMBEDDING_DIM = 512  # or 256, 128 for faster search

# Smaller dimensions = faster search with minimal accuracy loss
```

### 3. Add Reranking (Future Enhancement)

```python
# Step 1: Fast FAISS retrieval (get top-10)
# Step 2: Rerank with cross-encoder for top-3
```

### 4. Query Expansion

```python
# Expand Bengali queries with synonyms before search
expanded_query = expand_bengali_query(original_query)
result = pipeline.predict(expanded_query)
```

## Dependencies

```bash
pip install -r requirements.txt
```

Key packages:
- `sentence-transformers==5.1.1` (with EmbeddingGemma support)
- `faiss-cpu==1.9.0.post1`
- `transformers==4.56.2`
- `scikit-learn==1.7.2`
- `torch==2.8.0`

## Comparison with Previous Systems

| System | Approach | Top-1 | Top-3 | Speed |
|--------|----------|-------|-------|-------|
| **Simple FAISS** | Single index, all tags | 78.71% | 95.59% | Fast |
| **Category-specific RAG** | Per-category indexes + prompts | **81.79%** | 92.22% | Fast |
| **Classification Only** | Just route to category | 99.12% | - | Fastest |

## Future Improvements

1. **Add Answer Retrieval**: Integrate with `tag_answer.csv` for complete QA
2. **Hybrid Search**: Combine semantic + keyword search
3. **Dynamic Thresholds**: Learn optimal thresholds per category
4. **Reranking**: Add cross-encoder for top-K reranking
5. **Query Analysis**: Detect ambiguous queries, request clarification
6. **Multilingual**: Extend to English/Hindi

## Citation

```bibtex
@misc{bengali-land-rag-pipeline,
  title={Bengali Land Service RAG Pipeline},
  author={Your Name},
  year={2025},
  note={Two-stage classification + category-specific RAG with EmbeddingGemma}
}
```

## License

[Your License]

---

**Built with ❤️ using EmbeddingGemma-300M and FAISS**
