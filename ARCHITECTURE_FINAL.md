# 🏗️ Clean RAG Pipeline Architecture

**Status**: ✅ Refactored and Polished  
**Accuracy**: 81.79% (557/681)  
**Commits**: 3 safety commits

---

## 🎯 Questions & Answers

### **Q1: What index key is used for FAISS?**
**A**: `IndexFlatIP` (Inner Product)

- Normalized embeddings make Inner Product = Cosine Similarity
- Exact search (not approximate)
- Fast for <1M vectors

### **Q2: Who does semantic similarity?**
**A**: **Both** `gemma-embedding-300M` **AND** `FAISS` work together:

```
gemma-embedding-300M:  Converts Bengali text → 768-dim vectors
FAISS IndexFlatIP:     Searches vectors → Returns nearest neighbors
```

### **Q3: Why use rag_cache/ when train.csv never updated?**
**A**: **Smart auto-caching** - rebuilds only if:
- train.csv files are modified
- Number of samples changes
- Cache doesn't exist

No manual intervention needed!

---

## 🔧 Current Active System

```
User Query (Bengali)
      ↓
[GemmaClassifier]
      ↓
Predicted Category (KHATIYAN/LDT/LSG/MUTATION)
      ↓
[CategoryRAG for that category]
      ↓
gemma-embedding-300M: Query → 768-dim vector
      ↓
FAISS IndexFlatIP: Search rag_cache/CATEGORY/
      ↓
Top-1 most similar training question
      ↓
Return: predicted_tag, confidence, answer
```

---

## 📁 File Organization

### **Core Pipeline** (5 files)
```
gemma_classifier.py           → Routes query to category
category_rag.py               → RAG search within category
integrated_rag_pipeline.py    → Orchestrates classifier + RAG
config_rag.py                 → Configuration
utils.py                      → load_tag_answers()
```

### **Evaluation** (4 files)
```
evaluate_to_csv.py            → Generate eval_output.txt
evaluate_rag_pipeline.py      → Comprehensive metrics
evaluate_rag_with_answers.py  → Eval with Bengali answers
evaluate_model.py             → Classifier only
```

### **Inference** (3 files)
```
inference_from_input.py       → Process input.txt → answers
inference_from_file.py        → Batch processing
generate_predictions_with_answers.py → All test queries
```

### **Data Storage**
```
rag_cache/                    → FAISS indexes (auto-cached)
  ├── KHATIYAN/               → 628 question embeddings
  ├── LDT/                    → 988 question embeddings
  ├── LSG/                    → 360 question embeddings
  └── MUTATION/               → 920 question embeddings

complete_data/                → Train/test CSV files
tag_answer.csv                → Tag → Bengali answer mappings
```

---

## 🗑️ Removed Redundancies

| Item | Why Removed |
|------|-------------|
| **Thresholds (0.75)** | Never enforced - 95% correct predictions below threshold |
| **owns_model flag** | Set but never checked |
| **Top-3/Top-5 metrics** | Calculated but never reported |
| **queries_file config** | Pointed to deleted files |
| **integrated_pipeline.py** | Legacy - replaced by integrated_rag_pipeline.py |
| **semantic_search.py** | Legacy - replaced by category_rag.py |
| **faiss_indexes/** | Duplicate of rag_cache/ |
| **5× load_tag_answers()** | Consolidated into utils.py |

---

## 📊 Output Files

### **eval_output.txt** (For Test Set Evaluation)
```csv
question,predicted_tag,actual_tag,top-1_similarity,correct
ভূমি অফিসে মৌজা ম্যাপের আবেদন কিভাবে করব?,mouja_map_applicaton_procedure,mouja_map_applicaton_procedure,0.7037,✓
```

**5 columns**:
1. `question` - Bengali test question
2. `predicted_tag` - What RAG predicted
3. `actual_tag` - Ground truth
4. `top-1_similarity` - Confidence score (0-1)
5. `correct` - ✓ (correct) or ✗ (wrong)

### **Inference Output** (From input.txt)
```
Question: খতিয়ান কি?
Tag Name: khatian_definition
Category: KHATIYAN
Confidence: 0.6112
Answer: ধন্যবাদ, খতিয়ান বা পর্চা হলো ভূমি জরিপের পর...
```

**3 columns**: question | tag_name | answer

---

## 🎯 Performance

| Category | Accuracy | Samples |
|----------|----------|---------|
| KHATIYAN | 90.41% | 146 |
| LDT | 73.93% | 234 |
| LSG | 87.36% | 87 |
| MUTATION | 82.24% | 214 |
| **TOTAL** | **81.79%** | **681** |

---

## 🚀 How to Use

### **1. Evaluate on Test Sets**
```bash
python evaluate_to_csv.py
# Generates: eval_output.txt (5 columns)
```

### **2. Inference on New Questions**
```bash
echo "আমার প্রশ্ন এখানে" >> input.txt
python inference_from_input.py
# Prints: question | tag_name | answer
```

### **3. Generate All Predictions with Answers**
```bash
python generate_predictions_with_answers.py
# Generates: output.txt (681 queries with full Bengali answers)
```

---

## 💾 Smart Caching

FAISS indexes in `rag_cache/` are automatically managed:

- ✅ **Cache hit**: Loads existing index (fast!)
- 🔄 **Cache miss**: Rebuilds from train.csv (first run only)
- 🔄 **Cache invalid**: Rebuilds if train.csv changed

No manual cache management needed!

---

## 🎓 Technical Details

### **Embedding Model**
- Name: `google/embeddinggemma-300m`
- Dimension: 768
- Normalization: Yes (required for cosine similarity)

### **FAISS Index**
- Type: `IndexFlatIP`
- Method: Exact search (not approximate)
- Similarity: Cosine (via inner product on normalized vectors)

### **Why Similarity Scores Are "Low"**

- EmbeddingGemma-300M typically produces 0.55-0.70 similarity
- This is **normal** for this model + Bengali text
- System uses **relative ranking**, not absolute thresholds
- Even 0.55 is correct if it's the **highest** among options

---

## ✅ Verification

All tests passing:
- ✅ eval_output.txt: 81.79% accuracy
- ✅ input.txt inference: All queries processed
- ✅ No thresholds in codebase
- ✅ No duplicate functions
- ✅ Single pipeline architecture
- ✅ Git commits successful

---

**Generated**: October 6, 2025  
**Commits**: e0e2c46 → 54a7c03 → f9b72f8
