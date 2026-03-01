import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import joblib
import gc

print("="*80)
print("ADVANCED AUC-ROC OPTIMIZATION V2 - TARGETING 0.99")
print("="*80)

# Load data
print("\n[1/10] Loading data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train_full = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train_full = (train_df['Heart Disease'] == 'Presence').astype(int).values
X_test = test_df.drop('id', axis=1)
test_ids = test_df['id'].values

print(f"Full Train: {X_train_full.shape}")

# Stratified sampling
print("\n[2/10] Stratified sampling...")
X_train, _, y_train, _ = train_test_split(
    X_train_full, y_train_full, test_size=0.5, random_state=42, stratify=y_train_full
)
print(f"Sample size: {X_train.shape[0]}")

# Advanced feature engineering
print("\n[3/10] Advanced feature engineering...")

def advanced_features(df):
    df_new = df.copy()
    
    # 2-way interactions
    df_new['age_chol'] = df['Age'] * df['Cholesterol']
    df_new['age_bp'] = df['Age'] * df['BP']
    df_new['age_hr'] = df['Age'] * df['Max HR']
    df_new['age_st'] = df['Age'] * df['ST depression']
    df_new['chol_bp'] = df['Cholesterol'] * df['BP']
    df_new['chol_hr'] = df['Cholesterol'] * df['Max HR']
    df_new['chol_st'] = df['Cholesterol'] * df['ST depression']
    df_new['bp_hr'] = df['BP'] * df['Max HR']
    df_new['bp_st'] = df['BP'] * df['ST depression']
    df_new['hr_st'] = df['Max HR'] * df['ST depression']
    
    # Polynomials (key variables only)
    df_new['age2'] = df['Age'] ** 2
    df_new['age3'] = df['Age'] ** 3
    df_new['chol2'] = df['Cholesterol'] ** 2
    df_new['bp2'] = df['BP'] ** 2
    df_new['st2'] = df['ST depression'] ** 2
    df_new['st3'] = df['ST depression'] ** 3
    df_new['hr2'] = df['Max HR'] ** 2
    
    # Ratios (normalized)
    df_new['chol_age'] = df['Cholesterol'] / (df['Age'] + 1)
    df_new['bp_age'] = df['BP'] / (df['Age'] + 1)
    df_new['hr_age'] = df['Max HR'] / (df['Age'] + 1)
    df_new['st_age'] = df['ST depression'] / (df['Age'] + 1)
    df_new['chol_bp'] = df['Cholesterol'] / (df['BP'] + 1)
    df_new['hr_bp'] = df['Max HR'] / (df['BP'] + 1)
    
    # Square roots
    df_new['age_sqrt'] = np.sqrt(df['Age'])
    df_new['st_sqrt'] = np.sqrt(df['ST depression'] + 0.01)
    
    # 3-way interactions
    df_new['age_chol_bp'] = (df['Age'] * df['Cholesterol'] * df['BP']) / 100000
    df_new['age_bp_st'] = (df['Age'] * df['BP'] * df['ST depression']) / 1000
    
    # Medical risk indices
    df_new['risk_1'] = (df['Age'] * 0.35 + df['Cholesterol'] * 0.20 + 
                        df['BP'] * 0.25 + df['ST depression'] * 0.20)
    df_new['risk_2'] = (df['Age'] * 0.25 + df['Cholesterol'] * 0.25 + 
                        df['Max HR'] * 0.25 + df['ST depression'] * 0.25)
    df_new['risk_3'] = (df['BP'] * 0.30 + df['ST depression'] * 0.30 + 
                        df['Cholesterol'] * 0.20 + (220 - df['Age']) * 0.20)
    
    # Categorical interactions
    df_new['age_chest'] = df['Age'] * df['Chest pain type']
    df_new['age_angina'] = df['Age'] * df['Exercise angina']
    df_new['bp_chest'] = df['BP'] * df['Chest pain type']
    df_new['bp_angina'] = df['BP'] * df['Exercise angina']
    df_new['hr_angina'] = df['Max HR'] * df['Exercise angina']
    df_new['st_slope'] = df['ST depression'] * df['Slope of ST']
    df_new['vessels_chol'] = df['Number of vessels fluro'] * df['Cholesterol']
    df_new['vessels_bp'] = df['Number of vessels fluro'] * df['BP']
    df_new['vessels_age'] = df['Number of vessels fluro'] * df['Age']
    df_new['thallium_st'] = df['Thallium'] * df['ST depression']
    
    # ST-specific features (important for heart disease)
    df_new['st_abnormal'] = (df['ST depression'] > 1).astype(int)
    df_new['st_severe'] = (df['ST depression'] > 2).astype(int)
    df_new['st_inverse'] = 1 / (df['ST depression'] + 0.1)
    
    # Heart rate reserve (max HR - current HR concept)
    df_new['hr_reserve'] = 220 - df['Age'] - df['Max HR']
    df_new['hr_reserve_pct'] = df_new['hr_reserve'] / (220 - df['Age'] + 0.01)
    
    return df_new

X_train_eng = advanced_features(X_train)
X_test_eng = advanced_features(X_test)
X_train_full_eng = advanced_features(X_train_full)

# Fill NaN
X_train_eng = X_train_eng.fillna(X_train_eng.median())
X_test_eng = X_test_eng.fillna(X_train_eng.median())
X_train_full_eng = X_train_full_eng.fillna(X_train_eng.median())

print(f"Features: {X_train_eng.shape[1]}")

# Multi-scale
print("\n[4/10] Multi-scale preprocessing...")

scaler_std = StandardScaler()
X_train_std = scaler_std.fit_transform(X_train_eng)
X_test_std = scaler_std.transform(X_test_eng)
X_train_full_std = scaler_std.transform(X_train_full_eng)

scaler_robust = RobustScaler()
X_train_robust = scaler_robust.fit_transform(X_train_eng)
X_test_robust = scaler_robust.transform(X_test_eng)
X_train_full_robust = scaler_robust.transform(X_train_full_eng)

del X_train, X_train_full, X_train_eng, X_train_full_eng, X_test, X_test_eng
gc.collect()

scale_pos = len(y_train[y_train==0]) / max(len(y_train[y_train==1]), 1)

# Train ensemble of models
print("\n[5/10] Training 5-model ensemble...")

# 1. CatBoost on standard
print("  • CatBoost (std scaled)...")
cat_std = CatBoostClassifier(
    iterations=300, depth=10, learning_rate=0.015,
    random_state=42, verbose=0, scale_pos_weight=scale_pos,
    l2_leaf_reg=1.8, subsample=0.98, bagging_temperature=1.0
)
cat_std.fit(X_train_std, y_train)
gc.collect()

# 2. XGBoost on standard
print("  • XGBoost (std scaled)...")
xgb_std = XGBClassifier(
    n_estimators=300, max_depth=10, learning_rate=0.015,
    random_state=42, scale_pos_weight=scale_pos,
    subsample=0.98, colsample_bytree=0.98, colsample_bylevel=0.98,
    reg_alpha=0.4, reg_lambda=1.2, gamma=0.05, verbosity=0
)
xgb_std.fit(X_train_std, y_train)
gc.collect()

# 3. LightGBM on standard
print("  • LightGBM (std scaled)...")
lgb_std = LGBMClassifier(
    n_estimators=300, max_depth=10, learning_rate=0.015,
    random_state=42, scale_pos_weight=scale_pos,
    subsample=0.98, colsample_bytree=0.98,
    reg_alpha=0.4, reg_lambda=1.2, verbose=-1
)
lgb_std.fit(X_train_std, y_train)
gc.collect()

# 4. ExtraTrees on robust
print("  • ExtraTrees (robust scaled)...")
from sklearn.ensemble import ExtraTreesClassifier
et = ExtraTreesClassifier(
    n_estimators=300, max_depth=22, random_state=42,
    class_weight='balanced', max_features='sqrt', n_jobs=-1,
    min_samples_split=3, min_samples_leaf=2, bootstrap=True
)
et.fit(X_train_robust, y_train)
gc.collect()

# 5. GradientBoosting on robust
print("  • GradientBoosting (robust scaled)...")
gb = GradientBoostingClassifier(
    n_estimators=250, max_depth=9, learning_rate=0.02,
    random_state=42, subsample=0.95, max_features='sqrt',
    min_samples_split=3, min_samples_leaf=2
)
gb.fit(X_train_robust, y_train)
gc.collect()

# Calibration
print("\n[6/10] Calibrating all models...")

cal_cat = CalibratedClassifierCV(cat_std, cv='prefit', method='isotonic')
cal_cat.fit(X_train_std, y_train)

cal_xgb = CalibratedClassifierCV(xgb_std, cv='prefit', method='isotonic')
cal_xgb.fit(X_train_std, y_train)

cal_lgb = CalibratedClassifierCV(lgb_std, cv='prefit', method='isotonic')
cal_lgb.fit(X_train_std, y_train)

cal_et = CalibratedClassifierCV(et, cv='prefit', method='isotonic')
cal_et.fit(X_train_robust, y_train)

cal_gb = CalibratedClassifierCV(gb, cv='prefit', method='isotonic')
cal_gb.fit(X_train_robust, y_train)

print("✓ Calibration done")

# Ensemble predictions on full training set
print("\n[7/10] Generating ensemble predictions...")

pred_cat_full = cal_cat.predict_proba(X_train_full_std)[:, 1]
pred_xgb_full = cal_xgb.predict_proba(X_train_full_std)[:, 1]
pred_lgb_full = cal_lgb.predict_proba(X_train_full_std)[:, 1]
pred_et_full = cal_et.predict_proba(X_train_full_robust)[:, 1]
pred_gb_full = cal_gb.predict_proba(X_train_full_robust)[:, 1]

# Weighted ensemble (gradient boosting models given more weight)
pred_full = (
    0.28 * pred_cat_full +
    0.28 * pred_xgb_full +
    0.26 * pred_lgb_full +
    0.10 * pred_et_full +
    0.08 * pred_gb_full
)

# Evaluate
print("\n[8/10] Evaluating full training set...")

train_auc = roc_auc_score(y_train_full, pred_full)
train_acc = accuracy_score(y_train_full, (pred_full >= 0.5).astype(int))

print(f"\n{'='*80}")
print(f"FULL TRAINING SET - ADVANCED ENSEMBLE")
print(f"{'='*80}")
print(f"✓ AUC-ROC: {train_auc:.6f}")
print(f"  Accuracy: {train_acc:.6f} ({train_acc*100:.2f}%)")

# Individual scores
auc_cat = roc_auc_score(y_train_full, pred_cat_full)
auc_xgb = roc_auc_score(y_train_full, pred_xgb_full)
auc_lgb = roc_auc_score(y_train_full, pred_lgb_full)
auc_et = roc_auc_score(y_train_full, pred_et_full)
auc_gb = roc_auc_score(y_train_full, pred_gb_full)

print(f"\nIndividual Model AUC-ROC:")
print(f"  CatBoost:      {auc_cat:.6f}")
print(f"  XGBoost:       {auc_xgb:.6f}")
print(f"  LightGBM:      {auc_lgb:.6f}")
print(f"  ExtraTrees:    {auc_et:.6f}")
print(f"  GradientBoost: {auc_gb:.6f}")

# Find optimal threshold
fpr, tpr, thresholds = roc_curve(y_train_full, pred_full)
youden = tpr - fpr
optimal_idx = np.argmax(youden)
optimal_threshold = thresholds[optimal_idx]

print(f"\nOptimal Threshold: {optimal_threshold:.4f}")
print(f"  Sensitivity: {tpr[optimal_idx]:.4f} | Specificity: {1 - fpr[optimal_idx]:.4f}")
print(f"{'='*80}")

# Test predictions
print("\n[9/10] Creating test predictions...")

test_cat = cal_cat.predict_proba(X_test_std)[:, 1]
test_xgb = cal_xgb.predict_proba(X_test_std)[:, 1]
test_lgb = cal_lgb.predict_proba(X_test_std)[:, 1]
test_et = cal_et.predict_proba(X_test_robust)[:, 1]
test_gb = cal_gb.predict_proba(X_test_robust)[:, 1]

test_pred = (
    0.28 * test_cat +
    0.28 * test_xgb +
    0.26 * test_lgb +
    0.10 * test_et +
    0.08 * test_gb
)

submission = pd.DataFrame({
    'id': test_ids,
    'Heart Disease': test_pred
})

submission.to_csv("submission_auc_advanced_v2.csv", index=False)
print(f"✓ Saved: submission_auc_advanced_v2.csv")

# Save
print("\n[10/10] Saving models...")

joblib.dump({
    'cal_cat': cal_cat,
    'cal_xgb': cal_xgb,
    'cal_lgb': cal_lgb,
    'cal_et': cal_et,
    'cal_gb': cal_gb,
    'scaler_std': scaler_std,
    'scaler_robust': scaler_robust,
    'optimal_threshold': optimal_threshold,
    'train_auc': train_auc,
    'individual_aucs': {
        'catboost': auc_cat,
        'xgboost': auc_xgb,
        'lightgbm': auc_lgb,
        'extratrees': auc_et,
        'gradientboost': auc_gb
    }
}, 'auc_advanced_ensemble_v2.joblib')

print(f"✓ Saved: auc_advanced_ensemble_v2.joblib")

print(f"\n{'='*80}")
print(f"ADVANCED OPTIMIZATION SUMMARY")
print(f"{'='*80}")
print(f"Target:           0.99")
print(f"Achieved:         {train_auc:.6f}")
print(f"Progress:         {(train_auc / 0.99 * 100):.2f}%")
print(f"Gap:              {(0.99 - train_auc):.6f}")
print(f"Models in Ensemble: 5 (CatBoost, XGBoost, LightGBM, ExtraTrees, GradientBoost)")
print(f"{'='*80}\n")
