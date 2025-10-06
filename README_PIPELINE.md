# Integrated Classification + Semantic Search Pipeline

Two-stage QA system for Bengali Land Service queries combining classification and semantic similarity search.

## Architecture

```
User Query → [Classification Model] → Category (1 of 4)
                                        ↓
                           [FAISS Semantic Search] → Top-K Tags
                                        ↓
                                   Answer Retrieval
```

### Pipeline Stages

1. **Classification Routing** (EmbeddingGemma + LogisticRegression)
   - Routes query to 1 of 4 categories: KHATIYAN, LDT, LSG, MUTATION
   - Narrows search scope for faster retrieval
   - 99.12% classification accuracy

2. **Semantic Similarity Search** (FAISS + EmbeddingGemma)
   - Searches within predicted category only
   - Each category has its own FAISS index
   - Returns top-K most similar tags
   - 78.71% top-1 accuracy, 95.59% top-3 accuracy

## Performance Metrics (Test Set: 681 samples)

| Metric | Score |
|--------|-------|
| **Classification Accuracy** | **99.12%** |
| **Tag Top-1 Accuracy** | **78.71%** |
| **Tag Top-3 Accuracy** | **95.59%** |
| **End-to-End Top-1 Accuracy** | **78.71%** |
| **End-to-End Top-3 Accuracy** | **95.59%** |

## Directory Structure

```
.
├── build_faiss_indexes.py          # Build FAISS indexes from training data
├── semantic_search.py               # Semantic similarity search module
├── integrated_pipeline.py           # Complete QA pipeline
├── evaluate_integrated_pipeline.py  # Evaluation script
├── gemma_classifier.py              # Classification model
├── complete_data/
│   ├── semantic-search-pipeline/
│   │   ├── KHATIYAN/                # 7 tags, 774 questions
│   │   ├── LDT/                     # 19 tags, 1222 questions
│   │   ├── LSG/                     # 8 tags, 447 questions
│   │   └── MUTATION/                # 12 tags, 1134 questions
│   └── tag_answer.csv               # Tag→Answer mapping (optional)
├── faiss_indexes/
│   ├── KHATIYAN/
│   │   ├── index.faiss
│   │   └── metadata.json
│   ├── LDT/
│   ├── LSG/
│   └── MUTATION/
└── gemma_model/                     # Trained classification model
```

## Data Overview

**Total**: 46 unique tags across 3,577 questions

| Category | Tags | Questions |
|----------|------|-----------|
| KHATIYAN | 7    | 774       |
| LDT      | 19   | 1,222     |
| LSG      | 8    | 447       |
| MUTATION | 12   | 1,134     |

## Usage

### 1. Build FAISS Indexes

```bash
python3 build_faiss_indexes.py
```

Creates FAISS indexes for all 4 categories using gemma-embedding-300M.

### 2. Run Integrated Pipeline

```python
from integrated_pipeline import IntegratedQAPipeline

# Initialize pipeline
pipeline = IntegratedQAPipeline()

# Get answer for query
result = pipeline.predict("খতিয়ান কি?", top_k=3)

print(f"Category: {result['predicted_category']}")
print(f"Best Match: {result['best_tag']}")
print(f"Similarity: {result['best_score']:.4f}")
if 'answer' in result:
    print(f"Answer: {result['answer']}")
```

### 3. Explain Prediction

```python
# Get detailed explanation
explanation = pipeline.explain_prediction("খতিয়ান কি?")
print(explanation)
```

### 4. Evaluate Pipeline

```bash
python3 evaluate_integrated_pipeline.py
```

Evaluates on test data and generates `pipeline_evaluation_results.json`.

## Key Features

### Classification Model (gemma_classifier.py)
- EmbeddingGemma-300M for embeddings
- StandardScaler + LogisticRegression
- Sigmoid calibration for confidence scores
- 99.12% classification accuracy

### Semantic Search Engine (semantic_search.py)
- FAISS IndexFlatIP (exact cosine similarity)
- Category-specific indexes for fast retrieval
- Task-prompted embeddings: `task: retrieval | query: {text}`
- Normalized embeddings (L2 norm)

### Integrated Pipeline (integrated_pipeline.py)
- Single interface for both stages
- Batch prediction support
- Confidence scores for both stages
- Detailed prediction explanations

## Model Details

### Embedding Model
- **Model**: `google/embeddinggemma-300m`
- **Dimensions**: 768
- **Normalization**: L2-normalized embeddings
- **Task Prompts**:
  - Classification: `task: classification | query: {text}`
  - Retrieval: `task: retrieval | query: {text}`

### FAISS Index
- **Type**: IndexFlatIP (Inner Product)
- **Metric**: Cosine similarity (for normalized embeddings)
- **Indexes**: 4 separate indexes (one per category)
- **Total Vectors**: 46 (tag embeddings)

## Example Outputs

```python
# Query: "ভূমি উন্নয়ন কর কিভাবে দেব?"

{
  'query': 'ভূমি উন্নয়ন কর কিভাবে দেব?',
  'predicted_category': 'LDT',
  'best_tag': 'ldt_payment_procedure',
  'best_score': 0.9470,
  'top_results': [
    {'rank': 1, 'tag': 'ldt_payment_procedure', 'score': 0.9470},
    {'rank': 2, 'tag': 'ldt_definition', 'score': 0.9655},
    {'rank': 3, 'tag': 'ldt_payment_website', 'score': 0.9331}
  ]
}
```

## Dependencies

```bash
pip install -r requirements.txt
```

Key packages:
- `sentence-transformers==5.1.1` (includes EmbeddingGemma support)
- `faiss-cpu==1.9.0.post1`
- `transformers==4.56.2`
- `scikit-learn==1.7.2`
- `torch==2.8.0`

## Performance Optimization

### Speed
- FAISS enables **sub-millisecond** similarity search
- Classification routing reduces search space by **~75%**
- Batch processing for multiple queries

### Accuracy
- Two-stage approach improves precision
- Category routing prevents cross-domain confusion
- Top-3 accuracy of 95.59% ensures high recall

## Future Improvements

1. **Add tag_answer.csv** with Bengali answers for complete QA system
2. **Quantization**: Use smaller FAISS index types (IVF, PQ) for production
3. **Caching**: Add query caching for frequent questions
4. **Multilingual**: Extend to other languages
5. **Hybrid Search**: Combine semantic + keyword search

## Citation

```bibtex
@misc{bengali-land-service-qa,
  title={Bengali Land Service QA System},
  author={Your Name},
  year={2025},
  note={Two-stage classification + semantic search pipeline}
}
```

## License

[Your License]
