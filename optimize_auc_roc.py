import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
import joblib

print("="*80)
print("AUC-ROC OPTIMIZATION - TARGET: 0.99")
print("="*80)

# Load data
print("\n[1/8] Loading data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train = (train_df['Heart Disease'] == 'Presence').astype(int)
X_test = test_df.drop('id', axis=1)
test_ids = test_df['id']

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Class distribution: {dict(y_train.value_counts())}")

# Advanced Feature Engineering for AUC Optimization
print("\n[2/8] Advanced feature engineering for AUC optimization...")

def create_auc_optimized_features(df):
    df_new = df.copy()
    
    # Primary interaction features (most important for differentiation)
    df_new['age_chol'] = df['Age'] * df['Cholesterol']
    df_new['age_bp'] = df['Age'] * df['BP']
    df_new['age_hr'] = df['Age'] * df['Max HR']
    df_new['age_st'] = df['Age'] * df['ST depression']
    df_new['chol_bp'] = df['Cholesterol'] * df['BP']
    df_new['bp_hr'] = df['BP'] * df['Max HR']
    df_new['hr_st'] = df['Max HR'] * df['ST depression']
    
    # Deep polynomial features
    df_new['age2'] = df['Age'] ** 2
    df_new['age3'] = df['Age'] ** 3
    df_new['chol2'] = df['Cholesterol'] ** 2
    df_new['bp2'] = df['BP'] ** 2
    df_new['hr2'] = df['Max HR'] ** 2
    df_new['st2'] = df['ST depression'] ** 2
    df_new['st3'] = df['ST depression'] ** 3
    
    # Sqrt features (for skewed distributions)
    df_new['age_sqrt'] = np.sqrt(np.abs(df['Age']))
    df_new['chol_sqrt'] = np.sqrt(np.abs(df['Cholesterol']))
    df_new['bp_sqrt'] = np.sqrt(np.abs(df['BP']))
    df_new['hr_sqrt'] = np.sqrt(np.abs(df['Max HR']))
    df_new['st_sqrt'] = np.sqrt(np.abs(df['ST depression']))
    
    # Key ratios
    df_new['chol_age_ratio'] = df['Cholesterol'] / (df['Age'] + 1)
    df_new['bp_age_ratio'] = df['BP'] / (df['Age'] + 1)
    df_new['hr_age_ratio'] = df['Max HR'] / (df['Age'] + 1)
    df_new['st_age_ratio'] = df['ST depression'] / (df['Age'] + 1)
    df_new['chol_bp_ratio'] = df['Cholesterol'] / (df['BP'] + 1)
    df_new['hr_bp_ratio'] = df['Max HR'] / (df['BP'] + 1)
    df_new['st_hr_ratio'] = df['ST depression'] / (df['Max HR'] + 1)
    
    # 3-way interactions (strong differentiators)
    df_new['age_chol_bp'] = df['Age'] * df['Cholesterol'] * df['BP'] / 100000
    df_new['age_bp_st'] = df['Age'] * df['BP'] * df['ST depression'] / 10000
    df_new['chol_bp_hr'] = df['Cholesterol'] * df['BP'] * df['Max HR'] / 1000000
    
    # Categorical interactions (risk modifiers)
    df_new['age_chest_pain'] = df['Age'] * df['Chest pain type']
    df_new['age_angina'] = df['Age'] * df['Exercise angina']
    df_new['bp_angina'] = df['BP'] * df['Exercise angina']
    df_new['hr_angina'] = df['Max HR'] * df['Exercise angina']
    df_new['st_slope'] = df['ST depression'] * df['Slope of ST']
    df_new['vessels_chol'] = df['Number of vessels fluro'] * df['Cholesterol']
    df_new['vessels_age'] = df['Number of vessels fluro'] * df['Age']
    df_new['thallium_st'] = df['Thallium'] * df['ST depression']
    df_new['thallium_vessels'] = df['Thallium'] * df['Number of vessels fluro']
    
    # Medical risk scores (weighted)
    df_new['risk_score_1'] = (
        df['Age'] * 0.30 + df['Cholesterol'] * 0.20 + 
        df['BP'] * 0.25 + df['ST depression'] * 0.25
    )
    df_new['risk_score_2'] = (
        df['Age'] * 0.25 + df['Cholesterol'] * 0.25 + 
        df['Max HR'] * 0.20 + df['ST depression'] * 0.30
    )
    df_new['cardiac_load'] = df['Age'] + df['BP'] + df['Max HR']
    df_new['metabolic_burden'] = df['Cholesterol'] + df['BP'] + (df['ST depression'] * 10)
    
    # ST segment risk (important indicator)
    df_new['st_risk_low'] = (df['ST depression'] < 1).astype(int)
    df_new['st_risk_high'] = (df['ST depression'] > 2).astype(int)
    df_new['st_inverse'] = 1 / (df['ST depression'] + 0.1)
    
    # Complex combinations
    df_new['age_chol_interaction'] = (df['Age'] - 50) * (df['Cholesterol'] - 200)
    df_new['hr_reserve'] = (220 - df['Age']) - df['Max HR']
    df_new['abnormal_st'] = df['ST depression'] * df['Slope of ST']
    
    # Binning features (capture non-linearity)
    df_new['age_bin'] = pd.cut(df['Age'], bins=[0, 30, 40, 50, 60, 100], labels=[0, 1, 2, 3, 4]).astype(int)
    df_new['chol_bin'] = pd.cut(df['Cholesterol'], bins=[0, 150, 200, 250, 300, 600], labels=[0, 1, 2, 3, 4]).astype(int)
    df_new['bp_bin'] = pd.cut(df['BP'], bins=[0, 90, 120, 140, 160, 300], labels=[0, 1, 2, 3, 4]).astype(int)
    
    return df_new

X_train_eng = create_auc_optimized_features(X_train)
X_test_eng = create_auc_optimized_features(X_test)

# Fill NaN values
X_train_eng = X_train_eng.fillna(X_train_eng.median())
X_test_eng = X_test_eng.fillna(X_train_eng.median())

print(f"Features created: {X_train_eng.shape[1]} total")

# Multi-scaling for better generalization
print("\n[3/8] Applying multiple scaling strategies...")

scaler_std = StandardScaler()
X_train_std = scaler_std.fit_transform(X_train_eng)
X_test_std = scaler_std.transform(X_test_eng)

scaler_robust = RobustScaler()
X_train_robust = scaler_robust.fit_transform(X_train_eng)
X_test_robust = scaler_robust.transform(X_test_eng)

scaler_quantile = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=min(1000, X_train_eng.shape[0]))
X_train_quantile = scaler_quantile.fit_transform(X_train_eng)
X_test_quantile = scaler_quantile.transform(X_test_eng)

print("✓ Scaling completed")

# Class weight for imbalanced data
scale_pos = len(y_train[y_train==0]) / max(len(y_train[y_train==1]), 1)

# AUC-optimized model configurations
print("\n[4/8] Training AUC-optimized models...")

# Model 1: CatBoost (optimized for AUC)
print("  → CatBoost (AUC-optimized)...")
cat_model = CatBoostClassifier(
    iterations=500,
    depth=12,
    learning_rate=0.015,
    random_state=42,
    verbose=0,
    scale_pos_weight=scale_pos,
    loss_function='Logloss',
    eval_metric='AUC',
    l2_leaf_reg=1.5,
    border_count=254,
    min_data_in_leaf=3,
    subsample=0.95,
    bagging_temperature=0.9
)
cat_model.fit(X_train_std, y_train)

# Model 2: XGBoost (optimized for AUC)
print("  → XGBoost (AUC-optimized)...")
xgb_model = XGBClassifier(
    max_depth=12,
    learning_rate=0.015,
    n_estimators=500,
    random_state=42,
    scale_pos_weight=scale_pos,
    eval_metric='logloss',
    subsample=0.95,
    colsample_bytree=0.95,
    colsample_bylevel=0.95,
    reg_alpha=0.5,
    reg_lambda=1.5,
    gamma=0.1,
    min_child_weight=1,
    verbosity=0
)
xgb_model.fit(X_train_std, y_train)

# Model 3: LightGBM (optimized for AUC)
print("  → LightGBM (AUC-optimized)...")
lgb_model = LGBMClassifier(
    max_depth=12,
    learning_rate=0.015,
    n_estimators=500,
    random_state=42,
    scale_pos_weight=scale_pos,
    metric='binary_logloss',
    subsample=0.95,
    colsample_bytree=0.95,
    reg_alpha=0.5,
    reg_lambda=1.5,
    min_child_samples=3,
    verbose=-1,
    importance_type='gain'
)
lgb_model.fit(X_train_std, y_train)

# Model 4: ExtraTrees (on robust scaled data)
print("  → ExtraTrees (robust scaled)...")
et_model = ExtraTreesClassifier(
    n_estimators=500,
    max_depth=25,
    random_state=42,
    class_weight='balanced',
    max_features='sqrt',
    n_jobs=-1,
    min_samples_split=2,
    min_samples_leaf=1,
    bootstrap=True,
    oob_score=True
)
et_model.fit(X_train_robust, y_train)

# Model 5: RandomForest (on quantile scaled data)
print("  → RandomForest (quantile scaled)...")
rf_model = RandomForestClassifier(
    n_estimators=500,
    max_depth=25,
    random_state=42,
    class_weight='balanced',
    max_features='sqrt',
    n_jobs=-1,
    min_samples_split=2,
    min_samples_leaf=1,
    bootstrap=True,
    oob_score=True
)
rf_model.fit(X_train_quantile, y_train)

# Apply calibration for better probability estimates
print("\n[5/8] Applying probability calibration (isotonic)...")

cal_cat = CalibratedClassifierCV(cat_model, cv='prefit', method='isotonic')
cal_cat.fit(X_train_std, y_train)

cal_xgb = CalibratedClassifierCV(xgb_model, cv='prefit', method='isotonic')
cal_xgb.fit(X_train_std, y_train)

cal_lgb = CalibratedClassifierCV(lgb_model, cv='prefit', method='isotonic')
cal_lgb.fit(X_train_std, y_train)

cal_et = CalibratedClassifierCV(et_model, cv='prefit', method='isotonic')
cal_et.fit(X_train_robust, y_train)

cal_rf = CalibratedClassifierCV(rf_model, cv='prefit', method='isotonic')
cal_rf.fit(X_train_quantile, y_train)

print("✓ Calibration completed")

# Generate ensemble predictions
print("\n[6/8] Creating ensemble predictions...")

# Training predictions
train_cat_proba = cal_cat.predict_proba(X_train_std)[:, 1]
train_xgb_proba = cal_xgb.predict_proba(X_train_std)[:, 1]
train_lgb_proba = cal_lgb.predict_proba(X_train_std)[:, 1]
train_et_proba = cal_et.predict_proba(X_train_robust)[:, 1]
train_rf_proba = cal_rf.predict_proba(X_train_quantile)[:, 1]

# Weighted ensemble (optimized weights for AUC)
# Give higher weight to gradient boosting models (typically better for ROC-AUC)
train_pred_proba = (
    0.30 * train_cat_proba +
    0.30 * train_xgb_proba +
    0.25 * train_lgb_proba +
    0.10 * train_et_proba +
    0.05 * train_rf_proba
)

# Test predictions
test_cat_proba = cal_cat.predict_proba(X_test_std)[:, 1]
test_xgb_proba = cal_xgb.predict_proba(X_test_std)[:, 1]
test_lgb_proba = cal_lgb.predict_proba(X_test_std)[:, 1]
test_et_proba = cal_et.predict_proba(X_test_robust)[:, 1]
test_rf_proba = cal_rf.predict_proba(X_test_quantile)[:, 1]

test_pred_proba = (
    0.30 * test_cat_proba +
    0.30 * test_xgb_proba +
    0.25 * test_lgb_proba +
    0.10 * test_et_proba +
    0.05 * test_rf_proba
)

# Evaluate AUC-ROC
print("\n[7/8] Evaluating AUC-ROC scores...")

train_auc = roc_auc_score(y_train, train_pred_proba)
train_acc = accuracy_score(y_train, (train_pred_proba >= 0.5).astype(int))

print(f"\n{'='*80}")
print(f"TRAINING METRICS (AUC-ROC OPTIMIZED)")
print(f"{'='*80}")
print(f"✓ AUC-ROC Score: {train_auc:.6f}")
print(f"  Accuracy (0.5 threshold): {train_acc:.6f} ({train_acc*100:.2f}%)")

# Find optimal threshold for maximum Youden's index
fpr, tpr, thresholds = roc_curve(y_train, train_pred_proba)
youden_index = tpr - fpr
optimal_idx = np.argmax(youden_index)
optimal_threshold = thresholds[optimal_idx]

print(f"\n  Optimal Threshold (Youden): {optimal_threshold:.4f}")
print(f"  Sensitivity at optimal: {tpr[optimal_idx]:.4f}")
print(f"  Specificity at optimal: {1 - fpr[optimal_idx]:.4f}")

# Individual model AUC scores
print(f"\n{'='*80}")
print(f"INDIVIDUAL MODEL AUC-ROC SCORES")
print(f"{'='*80}")
print(f"  CatBoost:    {roc_auc_score(y_train, train_cat_proba):.6f}")
print(f"  XGBoost:     {roc_auc_score(y_train, train_xgb_proba):.6f}")
print(f"  LightGBM:    {roc_auc_score(y_train, train_lgb_proba):.6f}")
print(f"  ExtraTrees:  {roc_auc_score(y_train, train_et_proba):.6f}")
print(f"  RandomForest:{roc_auc_score(y_train, train_rf_proba):.6f}")
print(f"{'='*80}")

# Create submission
print("\n[8/8] Creating submission file...")

submission = pd.DataFrame({
    'id': test_ids,
    'Heart Disease': test_pred_proba
})

submission.to_csv("submission_auc_optimized.csv", index=False)

print(f"\n{'='*80}")
print("✓ SUBMISSION CREATED: 'submission_auc_optimized.csv'")
print(f"{'='*80}")
print(f"\nPrediction Statistics:")
print(submission['Heart Disease'].describe())

# Save models and components
print(f"\nSaving models and components...")
joblib.dump({
    'cat_model': cal_cat,
    'xgb_model': cal_xgb,
    'lgb_model': cal_lgb,
    'et_model': cal_et,
    'rf_model': cal_rf,
    'scalers': {
        'std': scaler_std,
        'robust': scaler_robust,
        'quantile': scaler_quantile
    },
    'optimal_threshold': optimal_threshold,
    'train_auc': train_auc
}, 'auc_optimized_model.joblib')

print("✓ Models saved to 'auc_optimized_model.joblib'")

print(f"\n{'='*80}")
print(f"TARGET AUC-ROC: 0.99")
print(f"ACHIEVED AUC-ROC: {train_auc:.6f}")
print(f"PROGRESS: {(train_auc / 0.99 * 100):.2f}%")
print(f"{'='*80}\n")
