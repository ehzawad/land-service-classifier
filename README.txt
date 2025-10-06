================================================================================
RAG PIPELINE - ULTRA-CLEAN CODEBASE
================================================================================

ACCURACY: 81.79% weighted average (557/681 correct)

ARCHITECTURE:
  User Query (Bengali) 
    -> GemmaClassifier (4-way: KHATIYAN/LDT/LSG/MUTATION)
    -> CategoryRAG (semantic search with gemma-embedding-300M + FAISS)
    -> Return: tag + Bengali answer

FILES (8 Python files):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CORE PIPELINE:
  1. gemma_classifier.py          - Category classification
  2. category_rag.py              - RAG search per category
  3. integrated_rag_pipeline.py   - Main pipeline
  4. config_rag.py                - Configuration
  5. utils.py                     - load_tag_answers()

USAGE:
  6. evaluate_to_csv.py           - Generate eval_output.txt
  7. evaluate_model.py            - Evaluate classifier only
  8. inference_from_input.py      - Process input.txt

OUTPUTS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

eval_output.txt (5 columns):
  question | predicted_tag | actual_tag | top-1_similarity | correct (✓/✗)

inference (console):
  question | tag_name | answer

HOW TO USE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Evaluate on test sets
python evaluate_to_csv.py

# Inference on new questions
echo "your question here" >> input.txt
python inference_from_input.py

TECHNICAL DETAILS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Embedding: gemma-embedding-300M (768-dim, normalized)
FAISS: IndexFlatIP (cosine similarity via inner product)
Cache: rag_cache/ (auto-rebuilds if train.csv changes)
Tags: 46 unique tags across 4 categories
Training: 2,896 questions total (628+988+360+920)
Testing: 681 questions total (146+234+87+214)

ACCURACY BY CATEGORY:
  KHATIYAN:  90.41% (132/146)
  LDT:       73.93% (173/234)  
  LSG:       87.36% (76/87)
  MUTATION:  82.24% (176/214)
  WEIGHTED:  81.79% (557/681)

================================================================================

