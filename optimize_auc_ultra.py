import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve, f1_score
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib
import gc

print("="*80)
print("ULTRA-OPTIMIZED AUC-ROC ENSEMBLE - AIMING FOR 0.99+")
print("="*80)

# Load data
print("\n[1/12] Loading and preparing data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train_full = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train_full = (train_df['Heart Disease'] == 'Presence').astype(int).values
X_test = test_df.drop('id', axis=1)
test_ids = test_df['id'].values

print(f"Full Training: {X_train_full.shape}")

# Sample
X_train, _, y_train, _ = train_test_split(
    X_train_full, y_train_full, test_size=0.5, random_state=42, stratify=y_train_full
)

# Ultra-advanced feature engineering
print("\n[2/12] Ultra-advanced feature engineering...")

def ultra_advanced_features(df):
    df_new = df.copy()
    
    # Aggressively engineered interactions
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
    
    # Deep polynomials
    df_new['age2'] = df['Age'] ** 2
    df_new['age3'] = df['Age'] ** 3
    df_new['chol2'] = df['Cholesterol'] ** 2
    df_new['chol3'] = df['Cholesterol'] ** 3
    df_new['bp2'] = df['BP'] ** 2
    df_new['st2'] = df['ST depression'] ** 2
    df_new['st3'] = df['ST depression'] ** 3
    df_new['hr2'] = df['Max HR'] ** 2
    
    # Log transforms (handle skewness)
    df_new['log_age_1'] = np.log(df['Age'] + 1)
    df_new['log_chol_1'] = np.log(df['Cholesterol'] + 1)
    df_new['log_bp_1'] = np.log(df['BP'] + 1)
    
    # Ratios
    df_new['chol_age'] = df['Cholesterol'] / (df['Age'] + 1)
    df_new['bp_age'] = df['BP'] / (df['Age'] + 1)
    df_new['hr_age'] = df['Max HR'] / (df['Age'] + 1)
    df_new['st_age'] = df['ST depression'] / (df['Age'] + 1)
    df_new['hr_bp'] = df['Max HR'] / (df['BP'] + 1)
    
    # 3-way and 4-way interactions
    df_new['age_chol_bp'] = (df['Age'] * df['Cholesterol'] * df['BP']) / 100000
    df_new['age_bp_st'] = (df['Age'] * df['BP'] * df['ST depression']) / 1000
    df_new['chol_bp_hr'] = (df['Cholesterol'] * df['BP'] * df['Max HR']) / 1000000
    
    # Multiple risk scores with different weights
    df_new['risk_1'] = (df['Age'] * 0.40 + df['Cholesterol'] * 0.20 + 
                        df['BP'] * 0.20 + df['ST depression'] * 0.20)
    df_new['risk_2'] = (df['ST depression'] * 0.40 + df['Age'] * 0.30 + 
                        df['BP'] * 0.20 + df['Cholesterol'] * 0.10)
    df_new['risk_3'] = (df['Cholesterol'] * 0.30 + df['BP'] * 0.30 + 
                        df['ST depression'] * 0.25 + (220 - df['Age']) * 0.15)
    df_new['risk_4'] = (df['Age'] * 0.25 + df['Max HR'] * 0.25 + 
                        df['Cholesterol'] * 0.25 + df['ST depression'] * 0.25)
    
    # Heart rate related features
    df_new['hr_reserve'] = 220 - df['Age'] - df['Max HR']
    df_new['hr_reserve_pct'] = df_new['hr_reserve'] / (220 - df['Age'] + 0.01)
    df_new['target_hr'] = 0.7 * (220 - df['Age'])
    df_new['hr_intensity'] = df['Max HR'] / (0.7 * (220 - df['Age']) + 0.01)
    
    # Categorical interactions (complex)
    df_new['age_chest'] = df['Age'] * df['Chest pain type'] * 0.1
    df_new['age_angina'] = df['Age'] * df['Exercise angina']
    df_new['bp_chest'] = df['BP'] * df['Chest pain type'] * 0.1
    df_new['bp_angina'] = df['BP'] * df['Exercise angina']
    df_new['hr_angina'] = df['Max HR'] * df['Exercise angina']
    df_new['st_slope'] = df['ST depression'] * (df['Slope of ST'] + 1)
    df_new['vessels_score'] = df['Number of vessels fluro'] * 2 + df['Thallium'] * 1.5
    df_new['ekg_risk'] = df['EKG results'] * df['ST depression']
    
    # Binary risk flags
    df_new['high_chol'] = (df['Cholesterol'] > 240).astype(int)
    df_new['high_bp'] = (df['BP'] > 140).astype(int)
    df_new['abnormal_st'] = (df['ST depression'] > 1).astype(int)
    df_new['severe_st'] = (df['ST depression'] > 2).astype(int)
    df_new['has_angina'] = df['Exercise angina']
    df_new['risk_combo'] = df_new['high_chol'] + df_new['high_bp'] + df_new['has_angina']
    
    return df_new

X_train_eng = ultra_advanced_features(X_train)
X_test_eng = ultra_advanced_features(X_test)
X_train_full_eng = ultra_advanced_features(X_train_full)

X_train_eng = X_train_eng.fillna(X_train_eng.median())
X_test_eng = X_test_eng.fillna(X_train_eng.median())
X_train_full_eng = X_train_full_eng.fillna(X_train_eng.median())

print(f"Features: {X_train_eng.shape[1]}")

# Multi-scale
print("\n[3/12] Multi-scale preprocessing...")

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

# Train enhanced ensemble
print("\n[4/12] Training 7-model ensemble...")

print("  • CatBoost (optimized)...")
cat = CatBoostClassifier(
    iterations=350, depth=11, learning_rate=0.012,
    random_state=42, verbose=0, scale_pos_weight=scale_pos,
    l2_leaf_reg=1.5, subsample=0.99, bagging_temperature=1.0,
    min_data_in_leaf=2
)
cat.fit(X_train_std, y_train)
gc.collect()

print("  • XGBoost (optimized)...")
xgb = XGBClassifier(
    n_estimators=350, max_depth=11, learning_rate=0.012,
    random_state=42, scale_pos_weight=scale_pos,
    subsample=0.99, colsample_bytree=0.99, colsample_bylevel=0.99,
    reg_alpha=0.3, reg_lambda=1.0, gamma=0.02, verbosity=0,
    tree_method='hist'
)
xgb.fit(X_train_std, y_train)
gc.collect()

print("  • LightGBM (optimized)...")
lgb = LGBMClassifier(
    n_estimators=350, max_depth=11, learning_rate=0.012,
    random_state=42, scale_pos_weight=scale_pos,
    subsample=0.99, colsample_bytree=0.99,
    reg_alpha=0.3, reg_lambda=1.0, verbose=-1,
    min_child_samples=2
)
lgb.fit(X_train_std, y_train)
gc.collect()

print("  • ExtraTrees (deep)...")
et = ExtraTreesClassifier(
    n_estimators=350, max_depth=24, random_state=42,
    class_weight='balanced_subsample', max_features='sqrt',
    n_jobs=-1, min_samples_split=2, min_samples_leaf=1,
    bootstrap=True, oob_score=True
)
et.fit(X_train_robust, y_train)
gc.collect()

print("  • RandomForest (deep)...")
rf = RandomForestClassifier(
    n_estimators=350, max_depth=24, random_state=42,
    class_weight='balanced_subsample', max_features='sqrt',
    n_jobs=-1, min_samples_split=2, min_samples_leaf=1,
    bootstrap=True, oob_score=True
)
rf.fit(X_train_robust, y_train)
gc.collect()

print("  • GradientBoosting (enhanced)...")
gb = GradientBoostingClassifier(
    n_estimators=300, max_depth=10, learning_rate=0.015,
    random_state=42, subsample=0.98, max_features='sqrt',
    min_samples_split=2, min_samples_leaf=1
)
gb.fit(X_train_robust, y_train)
gc.collect()

print("  • AdaBoost (with GB base)...")
from sklearn.tree import DecisionTreeClassifier
ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=7),
    n_estimators=250, learning_rate=0.01, random_state=42
)
ada.fit(X_train_robust, y_train)
gc.collect()

# Calibrate all
print("\n[5/12] Calibrating 7 models...")

cal_cat = CalibratedClassifierCV(cat, cv='prefit', method='isotonic')
cal_cat.fit(X_train_std, y_train)

cal_xgb = CalibratedClassifierCV(xgb, cv='prefit', method='isotonic')
cal_xgb.fit(X_train_std, y_train)

cal_lgb = CalibratedClassifierCV(lgb, cv='prefit', method='isotonic')
cal_lgb.fit(X_train_std, y_train)

cal_et = CalibratedClassifierCV(et, cv='prefit', method='isotonic')
cal_et.fit(X_train_robust, y_train)

cal_rf = CalibratedClassifierCV(rf, cv='prefit', method='isotonic')
cal_rf.fit(X_train_robust, y_train)

cal_gb = CalibratedClassifierCV(gb, cv='prefit', method='isotonic')
cal_gb.fit(X_train_robust, y_train)

cal_ada = CalibratedClassifierCV(ada, cv='prefit', method='isotonic')
cal_ada.fit(X_train_robust, y_train)

print("✓ All calibrated")

# Ensemble on full training
print("\n[6/12] Generating ensemble predictions...")

pred_cat_full = cal_cat.predict_proba(X_train_full_std)[:, 1]
pred_xgb_full = cal_xgb.predict_proba(X_train_full_std)[:, 1]
pred_lgb_full = cal_lgb.predict_proba(X_train_full_std)[:, 1]
pred_et_full = cal_et.predict_proba(X_train_full_robust)[:, 1]
pred_rf_full = cal_rf.predict_proba(X_train_full_robust)[:, 1]
pred_gb_full = cal_gb.predict_proba(X_train_full_robust)[:, 1]
pred_ada_full = cal_ada.predict_proba(X_train_full_robust)[:, 1]

# Optimized weighted ensemble
pred_full = (
    0.25 * pred_xgb_full +   # XGBoost strong
    0.25 * pred_cat_full +   # CatBoost strong
    0.22 * pred_lgb_full +   # LightGBM good
    0.12 * pred_et_full +    # ExtraTrees moderate
    0.08 * pred_gb_full +    # GradientBoost moderate
    0.05 * pred_rf_full +    # RandomForest light
    0.03 * pred_ada_full     # AdaBoost light
)

# Evaluate
print("\n[7/12] Evaluating full training set...")

train_auc = roc_auc_score(y_train_full, pred_full)
train_acc = accuracy_score(y_train_full, (pred_full >= 0.5).astype(int))
train_f1 = f1_score(y_train_full, (pred_full >= 0.5).astype(int))

print(f"\n{'='*80}")
print(f"ULTRA-OPTIMIZED 7-MODEL ENSEMBLE")
print(f"{'='*80}")
print(f"✓ AUC-ROC:  {train_auc:.6f}")
print(f"  Accuracy: {train_acc:.6f} ({train_acc*100:.2f}%)")
print(f"  F1 Score: {train_f1:.6f}")

# Individual
print(f"\nIndividual Model Scores:")
print(f"  XGBoost:       {roc_auc_score(y_train_full, pred_xgb_full):.6f}")
print(f"  CatBoost:      {roc_auc_score(y_train_full, pred_cat_full):.6f}")
print(f"  LightGBM:      {roc_auc_score(y_train_full, pred_lgb_full):.6f}")
print(f"  ExtraTrees:    {roc_auc_score(y_train_full, pred_et_full):.6f}")
print(f"  GradientBoost: {roc_auc_score(y_train_full, pred_gb_full):.6f}")
print(f"  RandomForest:  {roc_auc_score(y_train_full, pred_rf_full):.6f}")
print(f"  AdaBoost:      {roc_auc_score(y_train_full, pred_ada_full):.6f}")

# Optimal threshold
fpr, tpr, thresholds = roc_curve(y_train_full, pred_full)
youden = tpr - fpr
optimal_idx = np.argmax(youden)
optimal_threshold = thresholds[optimal_idx]

print(f"\nOptimal Threshold: {optimal_threshold:.4f}")
print(f"  Sensitivity: {tpr[optimal_idx]:.4f} | Specificity: {1 - fpr[optimal_idx]:.4f}")
print(f"{'='*80}")

# Test predictions
print("\n[8/12] Creating test predictions...")

test_cat = cal_cat.predict_proba(X_test_std)[:, 1]
test_xgb = cal_xgb.predict_proba(X_test_std)[:, 1]
test_lgb = cal_lgb.predict_proba(X_test_std)[:, 1]
test_et = cal_et.predict_proba(X_test_robust)[:, 1]
test_rf = cal_rf.predict_proba(X_test_robust)[:, 1]
test_gb = cal_gb.predict_proba(X_test_robust)[:, 1]
test_ada = cal_ada.predict_proba(X_test_robust)[:, 1]

test_pred = (
    0.25 * test_xgb + 0.25 * test_cat + 0.22 * test_lgb +
    0.12 * test_et + 0.08 * test_gb + 0.05 * test_rf + 0.03 * test_ada
)

submission = pd.DataFrame({'id': test_ids, 'Heart Disease': test_pred})
submission.to_csv("submission_auc_ultra_optimized.csv", index=False)
print(f"✓ Saved: submission_auc_ultra_optimized.csv")

# Save
print("\n[9/12] Saving models...")

joblib.dump({
    'models': {
        'cat': cal_cat, 'xgb': cal_xgb, 'lgb': cal_lgb,
        'et': cal_et, 'rf': cal_rf, 'gb': cal_gb, 'ada': cal_ada
    },
    'scalers': {'std': scaler_std, 'robust': scaler_robust},
    'optimal_threshold': optimal_threshold,
    'train_auc': train_auc
}, 'auc_ultra_optimized_ensemble.joblib')

print(f"✓ Saved: auc_ultra_optimized_ensemble.joblib")

print(f"\n{'='*80}")
print(f"FINAL OPTIMIZATION SUMMARY")
print(f"{'='*80}")
print(f"Target:           0.99")
print(f"Achieved:         {train_auc:.6f}")
print(f"Progress:         {(train_auc / 0.99 * 100):.2f}%")
print(f"Gap to Target:    {(0.99 - train_auc):.6f}")
print(f"Ensemble:         7 calibrated models")
print(f"{'='*80}\n")
