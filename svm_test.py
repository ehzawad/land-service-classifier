#!/usr/bin/env python3
"""
SVM Test - Compare against LogisticRegression baseline
"""

import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score
from sklearn.svm import SVC

print("⚡ SVM RBF TEST")
print("=" * 20)

# Load cached embeddings
print("📁 Loading cached embeddings...")
with open('train_embeddings.pkl', 'rb') as f:
    train_data = pickle.load(f)
X_train, y_train = train_data['X'], train_data['y']

with open('test_embeddings.pkl', 'rb') as f:
    test_data = pickle.load(f)
X_test, y_test = test_data['X'], test_data['y']

# Train/validation split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
)

# Scale data
scaler = StandardScaler()
X_tr_scaled = scaler.fit_transform(X_tr)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Test SVM RBF
print("🔍 Testing SVM RBF")
clf = SVC(
    C=2.0, kernel='rbf', gamma='scale', probability=True,
    class_weight='balanced', random_state=42
)

print("   Training...")
clf.fit(X_tr_scaled, y_tr)

print("   Evaluating on validation...")
val_pred = clf.predict(X_val_scaled)
val_balanced_acc = balanced_accuracy_score(y_val, val_pred)
val_f1 = f1_score(y_val, val_pred, average='macro')

print(f"   ✅ Val Balanced Acc: {val_balanced_acc:.4f}")
print(f"   ✅ Val F1 Macro: {val_f1:.4f}")

print("   Testing on test set...")
test_pred = clf.predict(X_test_scaled)
test_balanced_acc = balanced_accuracy_score(y_test, test_pred)
test_f1_macro = f1_score(y_test, test_pred, average='macro')

print(f"📈 Test Balanced Accuracy: {test_balanced_acc:.4f}")
print(f"📈 Test F1 Macro: {test_f1_macro:.4f}")

# Compare with baseline
baseline = 0.9922
improvement = ((test_balanced_acc - baseline) / baseline) * 100
print(f"\n📊 Baseline (LogisticRegression): {baseline:.4f}")
print(f"📊 SVM RBF: {test_balanced_acc:.4f}")
print(f"📊 Improvement: {improvement:+.2f}%")

if test_balanced_acc > baseline:
    print("🎯 SVM RBF WINS!")
else:
    print("🎯 LogisticRegression still better")