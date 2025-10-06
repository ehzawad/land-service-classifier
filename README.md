# RAG Pipeline for Bengali Land Services

**Accuracy**: 81.79% weighted average (557/681 correct predictions)

## Architecture

```
User Query (Bengali)
    |
    v
[GemmaClassifier] - 4-way classification
    |
    v
Category (KHATIYAN / LDT / LSG / MUTATION)
    |
    v
[CategoryRAG] - Semantic search with FAISS
    |
    v
Tag + Bengali Answer
```

## Core Components

- **gemma_classifier.py**: 4-way category classification using gemma-embedding-300M
- **category_rag.py**: Semantic search within each category using FAISS IndexFlatIP
- **integrated_rag_pipeline.py**: Orchestrates classifier + RAG
- **config_rag.py**: Configuration (paths, model names, prompts)
- **utils.py**: Shared utilities (load_tag_answers function)

## How to Run

### 1. Evaluate on Test Sets
```bash
python evaluate_to_csv.py
```
**Output**: `eval_output.txt` (683 lines, 5 columns)
- question, predicted_tag, actual_tag, top-1_similarity, correct (tick/cross)

### 2. Inference on New Questions
```bash
# Add questions to input.txt (one per line)
python inference_from_input.py
```
**Output**: `output.txt` (3 columns)
- question, tag, answer

### 3. Evaluate Classifier Only
```bash
python evaluate_model.py
```
**Output**: Confusion matrix and classification metrics

## File Structure

```
Core Pipeline (5 files):
  gemma_classifier.py        - Category classification
  category_rag.py            - RAG per category
  integrated_rag_pipeline.py - Main orchestrator
  config_rag.py              - Configuration
  utils.py                   - Utilities

Scripts (3 files):
  evaluate_to_csv.py         - Test evaluation
  evaluate_model.py          - Classifier evaluation
  inference_from_input.py    - Inference from input.txt

Data:
  rag_cache/                 - FAISS indexes (auto-cached)
  complete_data/             - Train/test CSV files
  tag_answer.csv             - Tag to answer mappings
  gemma_model/               - Trained classifier + metrics
  
Outputs:
  eval_output.txt            - Test evaluation results
  output.txt                 - Inference results
  input.txt                  - User queries
```

## Technical Details

**Embedding Model**: google/embeddinggemma-300M (768-dim, normalized)

**FAISS Index**: IndexFlatIP (Inner Product = Cosine Similarity for normalized vectors)

**Cache**: rag_cache/ auto-rebuilds if train.csv files change

**Categories**: KHATIYAN (90.41%), LDT (73.93%), LSG (87.36%), MUTATION (82.24%)

## Data

- Training: 2,896 questions (628+988+360+920)
- Testing: 681 questions (146+234+87+214)
- Tags: 46 unique tags
- Answers: 46 Bengali responses

## Performance

| Category | Accuracy | Samples |
|----------|----------|---------|
| KHATIYAN | 90.41% | 146 |
| LDT | 73.93% | 234 |
| LSG | 87.36% | 87 |
| MUTATION | 82.24% | 214 |
| **Weighted** | **81.79%** | **681** |

## Notes

- Similarity scores typically range 0.55-0.70 (normal for this model)
- System uses relative ranking (top-1 most similar), not absolute thresholds
- FAISS performs exact search (not approximate)
- venv/ folder required to run (contains dependencies)

