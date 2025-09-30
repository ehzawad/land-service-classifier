# Bengali Land Service Classification

Optimized EmbeddingGemma classifier for categorizing Bengali land service questions into four categories: KHATIYAN, LDT, LSG, and MUTATION.

## Pipeline Architecture

EmbeddingGemma (300M) -> StandardScaler -> Logistic Regression -> Sigmoid Calibration (CV=5)

## Key Features

- Enhanced Bengali text normalization with stop word removal
- Train/validation/test split methodology with leakage prevention
- Hyperparameter optimization using GridSearchCV with StratifiedGroupKFold
- Sigmoid calibration for smooth decision boundaries
- L2 embedding normalization for stable training

## Usage

### Training

```bash
python gemma_classifier.py
```

Trains the model on `mol_train_dataset.csv` and saves to `gemma_model/` directory.

### Evaluation

```bash
python evaluate_model.py
```

Evaluates the trained model on `mol_test_dataset.csv` and generates:
- `confusion_matrix_analysis.png` - Visualization
- `evaluation_results.json` - Complete metrics
- `simple_confusion_analysis.json` - Misclassification details

## Dataset

- **Training**: 2,896 questions (`mol_train_dataset.csv`)
- **Testing**: 674 questions (`mol_test_dataset.csv`)

### Category Distribution

| Category | Training | Testing |
|----------|----------|---------|
| LDT      | 988      | 231     |
| MUTATION | 920      | 213     |
| KHATIYAN | 628      | 143     |
| LSG      | 360      | 87      |

## Dependencies

```bash
pip install -r requirements.txt
```

## Model Loading and Prediction

```python
from gemma_classifier import GemmaClassifier

classifier = GemmaClassifier()
classifier.load_model('./gemma_model')

# Predict
category, confidence = classifier.predict("আমার খতিয়ান দরকার", return_confidence=True)
```

## Output Structure

```
gemma_model/
├── final_calibrated_pipeline.pkl    # Trained model
├── final_grid_search.pkl            # Grid search results
├── config.json                      # Model configuration
├── confusion_matrix_analysis.png    # Visualization
├── evaluation_results.json          # Complete metrics
└── simple_confusion_analysis.json   # Misclassification analysis
```