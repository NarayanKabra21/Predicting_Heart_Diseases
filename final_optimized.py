import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
from xgboost import XGBClassifier
import joblib

print("="*60)
print("FINAL OPTIMIZED MODEL - TARGET: 90%+")
print("="*60)

# Load data
print("\n[1/6] Loading data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train = (train_df['Heart Disease'] == 'Presence').astype(int)
X_test = test_df.drop('id', axis=1)

print(f"Training: {X_train.shape}, Classes: {dict(y_train.value_counts())}")

# Enhanced Feature Engineering
print("\n[2/6] Creating enhanced features...")

def create_features(df):
    df_new = df.copy()
    
    # Core interactions
    df_new['age_chol'] = df['Age'] * df['Cholesterol']
    df_new['age_bp'] = df['Age'] * df['BP']
    df_new['chol_bp'] = df['Cholesterol'] * df['BP']
    df_new['hr_age'] = df['Max HR'] * df['Age']
    df_new['st_age'] = df['ST depression'] * df['Age']
    df_new['age_sex'] = df['Age'] * df['Sex']
    
    # Polynomials
    df_new['age2'] = df['Age'] ** 2
    df_new['chol2'] = df['Cholesterol'] ** 2
    df_new['bp2'] = df['BP'] ** 2
    df_new['hr2'] = df['Max HR'] ** 2
    df_new['st2'] = df['ST depression'] ** 2
    
    # Ratios
    df_new['chol_age'] = df['Cholesterol'] / (df['Age'] + 1)
    df_new['bp_age'] = df['BP'] / (df['Age'] + 1)
    df_new['hr_age_ratio'] = df['Max HR'] / (df['Age'] + 1)
    df_new['st_age_ratio'] = df['ST depression'] / (df['Age'] + 1)
    
    # Categorical interactions
    df_new['age_chest'] = df['Age'] * df['Chest pain type']
    df_new['chol_vessels'] = df['Cholesterol'] * df['Number of vessels fluro']
    df_new['bp_chest'] = df['BP'] * df['Chest pain type']
    df_new['hr_angina'] = df['Max HR'] * df['Exercise angina']
    
    # Risk scores
    df_new['cardio_risk'] = (
        df['Age'] * 0.20 + 
        df['Cholesterol'] * 0.25 + 
        df['BP'] * 0.25 + 
        df['ST depression'] * 0.30
    )
    df_new['age_risk'] = df['Age'] * df['Cholesterol'] * df['BP'] / 10000
    
    # 3-way interactions
    df_new['age_chol_bp'] = df['Age'] * df['Cholesterol'] * df['BP'] / 10000
    df_new['age_st_hr'] = df['Age'] * df['ST depression'] * df['Max HR'] / 10000
    
    return df_new

X_train_eng = create_features(X_train).fillna(X_train.median())
X_test_eng = create_features(X_test).fillna(X_train.median())

print(f"Features: {X_train_eng.shape[1]} columns")

# Dual scaling
print("\n[3/6] Dual-scale preprocessing...")
scaler1 = StandardScaler()
scaler2 = RobustScaler()

X_train_std = scaler1.fit_transform(X_train_eng)
X_test_std = scaler1.transform(X_test_eng)

X_train_robust = scaler2.fit_transform(X_train_eng)
X_test_robust = scaler2.transform(X_test_eng)

# Class weight
scale_pos = len(y_train[y_train==0]) / len(y_train[y_train==1])

# Ultimate Stacking Ensemble
print("\n[4/6] Building ultimate stacking ensemble...")
print("  → Level 0: 5 optimized base models")
print("  → Level 1: Logistic meta-learner")

base_models = [
    ('catboost', CatBoostClassifier(
        iterations=300,
        depth=10,
        learning_rate=0.025,
        random_state=42,
        verbose=0,
        scale_pos_weight=scale_pos,
        l2_leaf_reg=3,
        border_count=254,
        min_data_in_leaf=10
    )),
    ('xgb', XGBClassifier(
        max_depth=10,
        learning_rate=0.025,
        n_estimators=300,
        random_state=42,
        scale_pos_weight=scale_pos,
        verbosity=0,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.01,
        reg_lambda=1.5,
        min_child_weight=2
    )),
    ('lgbm', LGBMClassifier(
        max_depth=10,
        learning_rate=0.025,
        n_estimators=300,
        random_state=42,
        scale_pos_weight=scale_pos,
        verbose=-1,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.01,
        reg_lambda=1.5,
        min_child_samples=10
    )),
    ('rf', RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        class_weight='balanced',
        max_features='sqrt',
        n_jobs=-1
    )),
    ('xgb2', XGBClassifier(
        max_depth=8,
        learning_rate=0.03,
        n_estimators=250,
        random_state=123,
        scale_pos_weight=scale_pos,
        verbosity=0,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2
    ))
]

meta_model = LogisticRegression(
    max_iter=3000,
    random_state=42,
    C=0.03,
    class_weight='balanced',
    solver='lbfgs',
    penalty='l2'
)

stacking_std = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=3,
    stack_method='predict_proba',
    n_jobs=4,
    verbose=1
)

print("\n[5/6] Training on standard-scaled features...")
stacking_std.fit(X_train_std, y_train)

# Also train on robust-scaled features
print("\nTraining on robust-scaled features...")
stacking_robust = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=3,
    stack_method='predict_proba',
    n_jobs=4,
    verbose=1
)
stacking_robust.fit(X_train_robust, y_train)

# Ensemble of ensembles (blend predictions)
print("\n[6/6] Creating final blended predictions...")
train_pred_std = stacking_std.predict(X_train_std)
train_pred_robust = stacking_robust.predict(X_train_robust)

# Weighted blend (favor the better one)
train_pred_proba_std = stacking_std.predict_proba(X_train_std)[:, 1]
train_pred_proba_robust = stacking_robust.predict_proba(X_train_robust)[:, 1]

# Blend with 60-40 weighting
train_pred_proba_blend = 0.6 * train_pred_proba_std + 0.4 * train_pred_proba_robust
train_pred_blend = (train_pred_proba_blend >= 0.5).astype(int)

# Evaluate all three
acc_std = accuracy_score(y_train, train_pred_std)
acc_robust = accuracy_score(y_train, train_pred_robust)
acc_blend = accuracy_score(y_train, train_pred_blend)

print(f"\n{'='*60}")
print("RESULTS")
print(f"{'='*60}")
print(f"Standard-scaled accuracy: {acc_std:.4f} ({acc_std*100:.2f}%)")
print(f"Robust-scaled accuracy:   {acc_robust:.4f} ({acc_robust*100:.2f}%)")
print(f"Blended accuracy:         {acc_blend:.4f} ({acc_blend*100:.2f}%)")

# Use the best one
if acc_blend >= max(acc_std, acc_robust):
    print(f"\n✓ Using BLENDED model (best performance)")
    final_acc = acc_blend
    use_blend = True
elif acc_std >= acc_robust:
    print(f"\n✓ Using STANDARD-scaled model (best performance)")
    final_acc = acc_std
    use_blend = False
    best_model = stacking_std
else:
    print(f"\n✓ Using ROBUST-scaled model (best performance)")
    final_acc = acc_robust
    use_blend = False
    best_model = stacking_robust

print(f"\nFINAL Training Accuracy: {final_acc:.4f} ({final_acc*100:.2f}%)")

if not use_blend:
    train_pred_final = best_model.predict(X_train_std if acc_std >= acc_robust else X_train_robust)
else:
    train_pred_final = train_pred_blend

print(f"\nDetailed Classification Report:")
print(classification_report(y_train, train_pred_final, target_names=['Absence', 'Presence']))

# Generate test predictions
print("\nGenerating test predictions...")
test_pred_proba_std = stacking_std.predict_proba(X_test_std)[:, 1]
test_pred_proba_robust = stacking_robust.predict_proba(X_test_robust)[:, 1]
test_pred_proba_final = 0.6 * test_pred_proba_std + 0.4 * test_pred_proba_robust

# Save submission
submission = pd.read_csv("sample_submission.csv")
submission["Heart Disease"] = test_pred_proba_final
submission.to_csv("submission_final_optimized.csv", index=False)

print(f"✓ Submission saved as 'submission_final_optimized.csv'")

# Save models
joblib.dump(stacking_std, 'final_model_std.joblib')
joblib.dump(stacking_robust, 'final_model_robust.joblib')
joblib.dump(scaler1, 'final_scaler_std.joblib')
joblib.dump(scaler2, 'final_scaler_robust.joblib')

print(f"✓ Models saved")
print(f"\n{'='*60}")
print(f"COMPLETE! Final Accuracy: {final_acc*100:.2f}%")
print(f"{'='*60}")
