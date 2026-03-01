import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
import joblib
import gc

print("="*80)
print("AUC-ROC OPTIMIZATION - MEMORY EFFICIENT VERSION")
print("="*80)

# Load data with memory optimization
print("\n[1/8] Loading data...")
train_df = pd.read_csv("train.csv", dtype={'Age': 'float32', 'Cholesterol': 'float32', 'BP': 'float32', 'Max HR': 'float32'})
test_df = pd.read_csv("test.csv", dtype={'Age': 'float32', 'Cholesterol': 'float32', 'BP': 'float32', 'Max HR': 'float32'})

X_train = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train = (train_df['Heart Disease'] == 'Presence').astype(int).values
X_test = test_df.drop('id', axis=1)
test_ids = test_df['id'].values

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Class distribution: {dict(pd.Series(y_train).value_counts())}")

# Optimized Feature Engineering
print("\n[2/8] Creating optimized features...")

def create_optimized_features(df):
    df_new = pd.DataFrame()
    
    # Primary features (keep original)
    for col in df.columns:
        df_new[col] = df[col].astype('float32')
    
    # High-impact interactions only
    df_new['age_chol'] = (df['Age'] * df['Cholesterol']).astype('float32')
    df_new['age_bp'] = (df['Age'] * df['BP']).astype('float32')
    df_new['age_st'] = (df['Age'] * df['ST depression']).astype('float32')
    df_new['chol_bp'] = (df['Cholesterol'] * df['BP']).astype('float32')
    df_new['bp_st'] = (df['BP'] * df['ST depression']).astype('float32')
    
    # Key polynomials
    df_new['age2'] = (df['Age'] ** 2).astype('float32')
    df_new['chol2'] = (df['Cholesterol'] ** 2).astype('float32')
    df_new['bp2'] = (df['BP'] ** 2).astype('float32')
    df_new['st2'] = (df['ST depression'] ** 2).astype('float32')
    
    # Important ratios
    df_new['chol_age_ratio'] = (df['Cholesterol'] / (df['Age'] + 1)).astype('float32')
    df_new['bp_age_ratio'] = (df['BP'] / (df['Age'] + 1)).astype('float32')
    df_new['st_age_ratio'] = (df['ST depression'] / (df['Age'] + 1)).astype('float32')
    
    # Medical risk scores
    df_new['risk_score'] = (
        df['Age'] * 0.30 + df['Cholesterol'] * 0.20 + 
        df['BP'] * 0.25 + df['ST depression'] * 0.25
    ).astype('float32')
    
    # Categorical interactions
    df_new['age_angina'] = (df['Age'] * df['Exercise angina']).astype('float32')
    df_new['bp_angina'] = (df['BP'] * df['Exercise angina']).astype('float32')
    df_new['st_slope'] = (df['ST depression'] * df['Slope of ST']).astype('float32')
    df_new['vessels_chol'] = (df['Number of vessels fluro'] * df['Cholesterol']).astype('float32')
    
    return df_new

X_train_eng = create_optimized_features(X_train)
X_test_eng = create_optimized_features(X_test)

# Fill missing values
train_median = X_train_eng.median()
X_train_eng = X_train_eng.fillna(train_median)
X_test_eng = X_test_eng.fillna(train_median)

del X_train, X_test, train_df, test_df
gc.collect()

print(f"Features created: {X_train_eng.shape[1]} columns")

# Scaling
print("\n[3/8] Scaling data...")

scaler_std = StandardScaler()
X_train_std = scaler_std.fit_transform(X_train_eng).astype('float32')
X_test_std = scaler_std.transform(X_test_eng).astype('float32')

# Delete original engineered features to save memory
del X_train_eng, X_test_eng
gc.collect()

# Class weight
scale_pos = len(y_train[y_train==0]) / max(len(y_train[y_train==1]), 1)

# Train models
print("\n[4/8] Training AUC-optimized models...")

print("  → CatBoost...")
cat_model = CatBoostClassifier(
    iterations=300,
    depth=10,
    learning_rate=0.02,
    random_state=42,
    verbose=0,
    scale_pos_weight=scale_pos,
    loss_function='Logloss',
    l2_leaf_reg=2,
    subsample=0.95
)
cat_model.fit(X_train_std, y_train)
gc.collect()

print("  → XGBoost...")
xgb_model = XGBClassifier(
    max_depth=10,
    learning_rate=0.02,
    n_estimators=300,
    random_state=42,
    scale_pos_weight=scale_pos,
    subsample=0.95,
    colsample_bytree=0.95,
    reg_alpha=0.5,
    reg_lambda=1.5,
    verbosity=0,
    tree_method='hist',
    device='cpu'
)
xgb_model.fit(X_train_std, y_train)
gc.collect()

print("  → LightGBM...")
lgb_model = LGBMClassifier(
    max_depth=10,
    learning_rate=0.02,
    n_estimators=300,
    random_state=42,
    scale_pos_weight=scale_pos,
    subsample=0.95,
    colsample_bytree=0.95,
    reg_alpha=0.5,
    reg_lambda=1.5,
    verbose=-1
)
lgb_model.fit(X_train_std, y_train)
gc.collect()

# Calibration
print("\n[5/8] Applying calibration...")

cal_cat = CalibratedClassifierCV(cat_model, cv='prefit', method='isotonic')
cal_cat.fit(X_train_std, y_train)

cal_xgb = CalibratedClassifierCV(xgb_model, cv='prefit', method='isotonic')
cal_xgb.fit(X_train_std, y_train)

cal_lgb = CalibratedClassifierCV(lgb_model, cv='prefit', method='isotonic')
cal_lgb.fit(X_train_std, y_train)

print("✓ Calibration completed")

# Ensemble predictions
print("\n[6/8] Creating ensemble predictions...")

train_cat = cal_cat.predict_proba(X_train_std)[:, 1]
train_xgb = cal_xgb.predict_proba(X_train_std)[:, 1]
train_lgb = cal_lgb.predict_proba(X_train_std)[:, 1]

train_pred_proba = (0.35 * train_cat + 0.35 * train_xgb + 0.30 * train_lgb)

test_cat = cal_cat.predict_proba(X_test_std)[:, 1]
test_xgb = cal_xgb.predict_proba(X_test_std)[:, 1]
test_lgb = cal_lgb.predict_proba(X_test_std)[:, 1]

test_pred_proba = (0.35 * test_cat + 0.35 * test_xgb + 0.30 * test_lgb)

del X_train_std, X_test_std
gc.collect()

# Evaluate
print("\n[7/8] Evaluating AUC-ROC...")

train_auc = roc_auc_score(y_train, train_pred_proba)
train_acc = accuracy_score(y_train, (train_pred_proba >= 0.5).astype(int))

print(f"\n{'='*80}")
print(f"TRAINING METRICS (AUC-ROC OPTIMIZED)")
print(f"{'='*80}")
print(f"✓ AUC-ROC Score: {train_auc:.6f}")
print(f"  Accuracy: {train_acc:.6f} ({train_acc*100:.2f}%)")

# Optimal threshold
fpr, tpr, thresholds = roc_curve(y_train, train_pred_proba)
youden_index = tpr - fpr
optimal_idx = np.argmax(youden_index)
optimal_threshold = thresholds[optimal_idx]

print(f"\n  Optimal Threshold: {optimal_threshold:.4f}")
print(f"  Sensitivity: {tpr[optimal_idx]:.4f}")
print(f"  Specificity: {1 - fpr[optimal_idx]:.4f}")

# Individual scores
print(f"\n{'='*80}")
print(f"INDIVIDUAL MODEL SCORES")
print(f"{'='*80}")
print(f"  CatBoost:    {roc_auc_score(y_train, train_cat):.6f}")
print(f"  XGBoost:     {roc_auc_score(y_train, train_xgb):.6f}")
print(f"  LightGBM:    {roc_auc_score(y_train, train_lgb):.6f}")
print(f"{'='*80}")

# Create submission
print("\n[8/8] Creating submission...")

submission = pd.DataFrame({
    'id': test_ids,
    'Heart Disease': test_pred_proba
})

submission.to_csv("submission_auc_optimized.csv", index=False)
print(f"✓ Saved: submission_auc_optimized.csv")

# Save model
joblib.dump({
    'cal_cat': cal_cat,
    'cal_xgb': cal_xgb,
    'cal_lgb': cal_lgb,
    'scaler': scaler_std,
    'optimal_threshold': optimal_threshold,
    'train_auc': train_auc
}, 'auc_optimized_model.joblib')

print(f"\n{'='*80}")
print(f"TARGET: 0.99 | ACHIEVED: {train_auc:.6f}")
print(f"PROGRESS: {(train_auc / 0.99 * 100):.2f}%")
print(f"{'='*80}\n")
