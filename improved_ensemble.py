import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
from xgboost import XGBClassifier
import joblib

print("="*60)
print("OPTIMIZED ENSEMBLE FOR 90%+ ACCURACY")
print("="*60)

# Load data
print("\n[Step 1/5] Loading data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train = (train_df['Heart Disease'] == 'Presence').astype(int)
X_test = test_df.drop('id', axis=1)

print(f"Training shape: {X_train.shape}, Class distribution: {dict(y_train.value_counts())}")

# Advanced Feature Engineering
print("\n[Step 2/5] Creating engineered features...")

def engineer_features(df):
    df_new = df.copy()
    
    # Key interactions
    df_new['age_cholesterol'] = df['Age'] * df['Cholesterol']
    df_new['age_bp'] = df['Age'] * df['BP']
    df_new['cholesterol_bp'] = df['Cholesterol'] * df['BP']
    df_new['max_hr_age'] = df['Max HR'] * df['Age']
    df_new['st_age'] = df['ST depression'] * df['Age']
    
    # Polynomial
    df_new['age2'] = df['Age'] ** 2
    df_new['cholesterol2'] = df['Cholesterol'] ** 2
    df_new['bp2'] = df['BP'] ** 2
    
    # Ratios
    df_new['chol_age_ratio'] = df['Cholesterol'] / (df['Age'] + 1)
    df_new['bp_age_ratio'] = df['BP'] / (df['Age'] + 1)
    df_new['hr_age_ratio'] = df['Max HR'] / (df['Age'] + 1)
    
    # Risk score
    df_new['risk_score'] = (
        df['Age'] * 0.25 + df['Cholesterol'] * 0.25 + 
        df['BP'] * 0.20 + df['ST depression'] * 0.30
    )
    
    # Categorical interactions
    df_new['age_chest'] = df['Age'] * df['Chest pain type']
    df_new['chol_vessels'] = df['Cholesterol'] * df['Number of vessels fluro']
    
    return df_new

X_train_eng = engineer_features(X_train)
X_test_eng = engineer_features(X_test)

# Fill missing
X_train_eng = X_train_eng.fillna(X_train_eng.median())
X_test_eng = X_test_eng.fillna(X_train_eng.median())

print(f"Engineered features: {X_train_eng.shape[1]} columns")

# Scale
print("\n[Step 3/5] Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_eng)
X_test_scaled = scaler.transform(X_test_eng)

# Calculate class weight
scale_pos = len(y_train[y_train==0]) / len(y_train[y_train==1])

# Build Optimized Stacking Ensemble
print("\n[Step 4/5] Training optimized stacking ensemble...")
print("  → Base models: CatBoost, XGBoost, LightGBM, RandomForest")
print("  → Meta-model: Logistic Regression")

base_models = [
    ('catboost', CatBoostClassifier(
        iterations=250,
        depth=9,
        learning_rate=0.03,
        random_state=42,
        verbose=0,
        scale_pos_weight=scale_pos,
        l2_leaf_reg=4,
        border_count=128
    )),
    ('xgb', XGBClassifier(
        max_depth=9,
        learning_rate=0.03,
        n_estimators=250,
        random_state=42,
        scale_pos_weight=scale_pos,
        verbosity=0,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.01,
        reg_lambda=1
    )),
    ('lgbm', LGBMClassifier(
        max_depth=9,
        learning_rate=0.03,
        n_estimators=250,
        random_state=42,
        scale_pos_weight=scale_pos,
        verbose=-1,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.01,
        reg_lambda=1
    )),
    ('rf', RandomForestClassifier(
        n_estimators=250,
        max_depth=22,
        min_samples_split=3,
        min_samples_leaf=1,
        random_state=42,
        class_weight='balanced',
        max_features='sqrt',
        n_jobs=-1
    ))
]

meta_model = LogisticRegression(
    max_iter=2000,
    random_state=42,
    C=0.05,
    class_weight='balanced',
    solver='lbfgs'
)

stacking_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=3,  # Reduced from 5 for speed
    stack_method='predict_proba',
    n_jobs=4,  # Parallel jobs
    verbose=1
)

print("Training... (this may take a few minutes)")
stacking_clf.fit(X_train_scaled, y_train)

# Evaluate
print("\n[Step 5/5] Evaluating model...")
train_pred = stacking_clf.predict(X_train_scaled)
train_pred_proba = stacking_clf.predict_proba(X_train_scaled)[:, 1]

train_accuracy = accuracy_score(y_train, train_pred)
train_auc = roc_auc_score(y_train, train_pred_proba)

print(f"\n{'='*60}")
print(f"RESULTS")
print(f"{'='*60}")
print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Training AUC: {train_auc:.4f}")
print(f"\nDetailed Report:")
print(classification_report(y_train, train_pred, target_names=['Absence', 'Presence']))

# Generate test predictions
print("\nGenerating test predictions...")
test_pred_proba = stacking_clf.predict_proba(X_test_scaled)[:, 1]

# Save submission
submission = pd.read_csv("sample_submission.csv")
submission["Heart Disease"] = test_pred_proba
submission.to_csv("submission_improved.csv", index=False)

print(f"✓ Submission saved as 'submission_improved.csv'")
print(f"\nTest predictions summary:")
print(submission['Heart Disease'].describe())

# Save model
joblib.dump(stacking_clf, 'improved_model.joblib')
joblib.dump(scaler, 'improved_scaler.joblib')
print(f"✓ Model saved as 'improved_model.joblib'")
print(f"\n{'='*60}")
print("COMPLETE!")
print(f"{'='*60}")
