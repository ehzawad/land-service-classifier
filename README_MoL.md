# 🏛️ Ministry of Land (MoL) Dataset Project

## Quick Start Guide

This project provides tools to validate and clean the MoL question-answering datasets for training and evaluation.

### 📊 Datasets

| File | Description | Size | Status |
|------|-------------|------|--------|
| `gemma_train.csv` | Training dataset | 2,896 questions | ✅ Ready |
| `gemma_test.csv` | Original test dataset | 681 questions | ⚠️ Contains duplicates |
| `mol_test_dataset.csv` | **Cleaned test dataset** | 674 questions | ✅ **Use this!** |

### 🔧 Tools

#### 1. Dataset Validator
```bash
python mol_dataset_validator.py
```
- Checks for exact duplicate questions between train/test sets
- Analyzes highly similar questions  
- Validates category distributions
- Generates detailed reports

#### 2. Dataset Cleaner
```bash
python mol_dataset_cleaner.py
```
- Removes exact duplicates from test set
- Preserves category balance
- Creates cleaned dataset (`mol_test_dataset.csv`)

### 📋 Reports Generated

- `mol_data_analysis_report.txt` - Detailed analysis with all findings
- `mol_project_summary.md` - Comprehensive project documentation
- `README_MoL.md` - This quick-start guide

### 🎯 Usage Recommendation

**For Model Training & Evaluation:**
- **Training**: Use `gemma_train.csv` 
- **Testing**: Use `mol_test_dataset.csv` ✅

### ✅ Data Quality Status

- **Exact Duplicates**: 0 (removed 7 duplicates)
- **Data Leakage**: ❌ None detected
- **Category Balance**: ✅ Preserved across all datasets

### 📊 Category Distribution

| Category | Train | Test (Clean) | Percentage |
|----------|-------|--------------|------------|
| LDT | 988 | 231 | 34.3% |
| MUTATION | 920 | 213 | 31.6% |
| KHATIYAN | 628 | 143 | 21.2% |
| LSG | 360 | 87 | 12.9% |

### 🚀 Ready to Use!

Your MoL datasets are clean and validated. Use `mol_test_dataset.csv` for unbiased model evaluation.