#!/usr/bin/env python3
"""
Baseline Test - Just LogisticRegression first
"""

import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score
from sklearn.linear_model import LogisticRegression

print("⚡ BASELINE TEST - LogisticRegression Only")
print("=" * 45)

# Load cached embeddings
print("📁 Loading cached embeddings...")
with open('train_embeddings.pkl', 'rb') as f:
    train_data = pickle.load(f)
X_train, y_train = train_data['X'], train_data['y']

with open('test_embeddings.pkl', 'rb') as f:
    test_data = pickle.load(f)
X_test, y_test = test_data['X'], test_data['y']

print(f"📊 Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# Train/validation split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
)

# Scale data
scaler = StandardScaler()
X_tr_scaled = scaler.fit_transform(X_tr)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print(f"📐 Scaled train: {X_tr_scaled.shape}, val: {X_val_scaled.shape}")

# Test LogisticRegression
print("\n🔍 Testing LogisticRegression")
clf = LogisticRegression(
    C=1.0, solver='lbfgs', multi_class='multinomial',
    class_weight='balanced', max_iter=1000, random_state=42
)

print("   Training...")
clf.fit(X_tr_scaled, y_tr)

print("   Evaluating on validation...")
val_pred = clf.predict(X_val_scaled)
val_accuracy = accuracy_score(y_val, val_pred)
val_balanced_acc = balanced_accuracy_score(y_val, val_pred)
val_f1 = f1_score(y_val, val_pred, average='macro')

print(f"   ✅ Val Accuracy: {val_accuracy:.4f}")
print(f"   ✅ Val Balanced Acc: {val_balanced_acc:.4f}")
print(f"   ✅ Val F1 Macro: {val_f1:.4f}")

print("\n🚀 Testing on test set...")
test_pred = clf.predict(X_test_scaled)
test_accuracy = accuracy_score(y_test, test_pred)
test_balanced_acc = balanced_accuracy_score(y_test, test_pred)
test_f1_macro = f1_score(y_test, test_pred, average='macro')

print(f"📈 Test Accuracy: {test_accuracy:.4f}")
print(f"📈 Test Balanced Accuracy: {test_balanced_acc:.4f}")
print(f"📈 Test F1 Macro: {test_f1_macro:.4f}")

print(f"\n🎯 LogisticRegression Baseline: {test_balanced_acc:.4f}")