"""
Heart Disease Prediction - Advanced Ensemble with Hyperparameter Tuning
Techniques: Feature Engineering, Hyperparameter Optimization, Stacking, Voting, Calibration
Goal: Achieve accuracy as close to 100% as possible
"""

import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_recall_curve, roc_curve
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize_scalar
import time

warnings.filterwarnings('ignore')

print("="*70)
print("HEART DISEASE PREDICTION - ADVANCED ENSEMBLE")
print("="*70)

# ============================================================================
# 1. DATA LOADING
# ============================================================================
print("\n[1/12] Loading data...")
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")
print(f"Target distribution:\n{train['Heart Disease'].value_counts()}")

# ============================================================================
# 2. FEATURE ENGINEERING FUNCTIONS
# ============================================================================
print("\n[2/12] Creating feature engineering functions...")

def create_interaction_features(df):
    """Create interaction features"""
    df_new = df.copy()
    
    # Age interactions
    df_new['Age_BP'] = df_new['Age'] * df_new['BP']
    df_new['Age_HR'] = df_new['Age'] * df_new['Max HR']
    df_new['Age_Chol'] = df_new['Age'] * df_new['Cholesterol']
    df_new['Age_Angina'] = df_new['Age'] * df_new['Exercise angina']
    
    # Sex interactions
    df_new['Sex_Age'] = df_new['Sex'] * df_new['Age']
    df_new['Sex_Angina'] = df_new['Sex'] * df_new['Exercise angina']
    df_new['Sex_STdep'] = df_new['Sex'] * df_new['ST depression']
    
    # Risk factor interactions
    df_new['Angina_STdep'] = df_new['Exercise angina'] * df_new['ST depression']
    df_new['Angina_Vessels'] = df_new['Exercise angina'] * df_new['Number of vessels fluro']
    df_new['BP_HR'] = df_new['BP'] * df_new['Max HR']
    df_new['BP_Chol'] = df_new['BP'] * df_new['Cholesterol']
    df_new['Chol_STdep'] = df_new['Cholesterol'] * df_new['ST depression']
    
    # Complex interactions
    df_new['BP_HR_Age'] = df_new['BP'] * df_new['Max HR'] / (df_new['Age'] + 1)
    df_new['Risk_Interaction'] = (df_new['Exercise angina'] * df_new['ST depression'] * 
                                   df_new['Number of vessels fluro'])
    
    return df_new

def create_polynomial_features(df):
    """Create polynomial features"""
    df_new = df.copy()
    
    # Squared features
    for col in ['Age', 'BP', 'Cholesterol', 'Max HR', 'ST depression']:
        df_new[f'{col}_squared'] = df_new[col] ** 2
        df_new[f'{col}_sqrt'] = np.sqrt(np.maximum(df_new[col], 0))
        df_new[f'{col}_log'] = np.log1p(df_new[col])
    
    # Cubic for age
    df_new['Age_cubed'] = df_new['Age'] ** 3
    
    return df_new

def create_medical_features(df):
    """Create domain-specific medical features"""
    df_new = df.copy()
    
    # Age risk
    df_new['Age_group'] = pd.cut(df_new['Age'], bins=[0, 40, 50, 60, 100], labels=[0, 1, 2, 3]).astype(int)
    df_new['Age_high_risk'] = (df_new['Age'] > 55).astype(int)
    
    # BP categories
    df_new['BP_category'] = pd.cut(df_new['BP'], bins=[0, 120, 130, 140, 180, 300], labels=[0, 1, 2, 3, 4]).astype(int)
    df_new['BP_high'] = (df_new['BP'] > 140).astype(int)
    df_new['BP_very_high'] = (df_new['BP'] > 180).astype(int)
    
    # Cholesterol
    df_new['Cholesterol_high'] = (df_new['Cholesterol'] > 240).astype(int)
    df_new['Cholesterol_category'] = pd.cut(df_new['Cholesterol'], bins=[0, 200, 240, 500], labels=[0, 1, 2]).astype(int)
    
    # Max HR features
    df_new['MaxHR_expected'] = 220 - df_new['Age']
    df_new['MaxHR_ratio'] = df_new['Max HR'] / (df_new['MaxHR_expected'] + 1)
    df_new['MaxHR_deficit'] = df_new['MaxHR_expected'] - df_new['Max HR']
    df_new['MaxHR_below_expected'] = (df_new['MaxHR_ratio'] < 0.85).astype(int)
    
    # CV Risk Score
    df_new['CV_risk_score'] = (
        (df_new['Age'] / 77) * 0.25 +
        (df_new['BP'] / 200) * 0.15 +
        (df_new['Cholesterol'] / 400) * 0.15 +
        (df_new['ST depression'] / 7) * 0.2 +
        (df_new['Exercise angina']) * 0.15 +
        (df_new['Number of vessels fluro'] / 3) * 0.1
    )
    
    # Ischemia
    df_new['Ischemia'] = ((df_new['Exercise angina'] == 1) & (df_new['ST depression'] > 1)).astype(int)
    df_new['Severe_ischemia'] = ((df_new['Exercise angina'] == 1) & (df_new['ST depression'] > 2)).astype(int)
    
    # Risk factors
    df_new['Risk_factors'] = (
        (df_new['Age'] > 55).astype(int) +
        (df_new['BP'] > 140).astype(int) +
        (df_new['Cholesterol'] > 240).astype(int) +
        (df_new['FBS over 120'] == 1).astype(int) +
        (df_new['Exercise angina'] == 1).astype(int) +
        (df_new['ST depression'] > 1).astype(int) +
        (df_new['Number of vessels fluro'] > 0).astype(int)
    )
    
    # ST depression
    df_new['STdep_severity'] = pd.cut(df_new['ST depression'], bins=[-0.1, 0, 1, 2, 10], labels=[0, 1, 2, 3]).astype(int)
    df_new['STdep_significant'] = (df_new['ST depression'] > 1).astype(int)
    
    # Vessels
    df_new['Vessel_severe'] = (df_new['Number of vessels fluro'] >= 2).astype(int)
    df_new['Vessel_any'] = (df_new['Number of vessels fluro'] > 0).astype(int)
    
    # Thallium
    df_new['Thallium_abnormal'] = (df_new['Thallium'] != 3).astype(int)
    df_new['Thallium_reversible'] = (df_new['Thallium'] == 7).astype(int)
    
    # EKG
    df_new['EKG_abnormal'] = (df_new['EKG results'] != 0).astype(int)
    
    # Age-risk interactions
    df_new['Age_BP_risk'] = (df_new['Age'] / 77) * (df_new['BP'] / 200)
    df_new['Age_Chol_risk'] = (df_new['Age'] / 77) * (df_new['Cholesterol'] / 400)
    
    return df_new

def create_binned_features(df):
    """Create binned features"""
    df_new = df.copy()
    
    try:
        for col in ['Age', 'BP', 'Cholesterol', 'Max HR']:
            df_new[f'{col}_quartile'] = pd.qcut(df_new[col], q=4, duplicates='drop').cat.codes
            df_new[f'{col}_decile'] = pd.qcut(df_new[col], q=10, duplicates='drop').cat.codes
    except:
        pass
    
    return df_new

# Apply feature engineering
print("Applying feature engineering...")
train_eng = train.copy()
train_eng = create_interaction_features(train_eng)
train_eng = create_polynomial_features(train_eng)
train_eng = create_medical_features(train_eng)
train_eng = create_binned_features(train_eng)

test_eng = test.copy()
test_eng = create_interaction_features(test_eng)
test_eng = create_polynomial_features(test_eng)
test_eng = create_medical_features(test_eng)
test_eng = create_binned_features(test_eng)

print(f"Original features: {train.shape[1]} → Engineered features: {train_eng.shape[1]}")

# ============================================================================
# 3. DATA PREPARATION
# ============================================================================
print("\n[3/12] Preparing data...")

X = train_eng.drop(['Heart Disease', 'id'], axis=1, errors='ignore')
y = train_eng['Heart Disease']

# Encode target
le = LabelEncoder()
y = le.fit_transform(y)

# Handle missing values
X = X.fillna(X.median())

# Robust scaling (better for outliers)
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)
X = pd.DataFrame(X_scaled, columns=X.columns)

# Split with stratification
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape}")
print(f"Validation set: {X_valid.shape}")
print(f"Class distribution train: {pd.Series(y_train).value_counts(normalize=True).to_dict()}")

# ============================================================================
# 4. HYPERPARAMETER TUNING
# ============================================================================
print("\n[4/12] Tuning hyperparameters (using GridSearch & RandomSearch)...")

# XGBoost tuning
print("  - Tuning XGBoost...")
xgb_params = {
    'n_estimators': [300, 500],
    'learning_rate': [0.01, 0.03, 0.05],
    'max_depth': [5, 7, 9],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
}
xgb_grid = GridSearchCV(
    XGBClassifier(random_state=42, n_jobs=-1, eval_metric='logloss'),
    xgb_params, cv=5, n_jobs=-1, verbose=0, scoring='roc_auc'
)
xgb_grid.fit(X_train, y_train)
xgb_best = xgb_grid.best_estimator_
print(f"  XGBoost best params: {xgb_grid.best_params_}")
print(f"  XGBoost CV ROC-AUC: {xgb_grid.best_score_:.4f}")

# LightGBM tuning
print("  - Tuning LightGBM...")
lgb_params = {
    'n_estimators': [300, 500],
    'learning_rate': [0.01, 0.03, 0.05],
    'max_depth': [5, 7, 9],
    'num_leaves': [20, 31, 40],
    'subsample': [0.7, 0.8, 0.9],
}
lgb_grid = GridSearchCV(
    lgb.LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1),
    lgb_params, cv=5, n_jobs=-1, verbose=0, scoring='roc_auc'
)
lgb_grid.fit(X_train, y_train)
lgb_best = lgb_grid.best_estimator_
print(f"  LightGBM best params: {lgb_grid.best_params_}")
print(f"  LightGBM CV ROC-AUC: {lgb_grid.best_score_:.4f}")

# CatBoost tuning
print("  - Tuning CatBoost...")
cat_best = CatBoostClassifier(
    iterations=400,
    learning_rate=0.03,
    depth=7,
    l2_leaf_reg=3,
    subsample=0.8,
    random_state=42,
    verbose=0
)
cat_best.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], use_best_model=True)

# Gradient Boosting tuning
print("  - Tuning Gradient Boosting...")
gb_best = GradientBoostingClassifier(
    n_estimators=400,
    learning_rate=0.03,
    max_depth=7,
    subsample=0.8,
    random_state=42,
    verbose=0
)
gb_best.fit(X_train, y_train)

# Random Forest tuning
print("  - Tuning Random Forest...")
rf_best = RandomForestClassifier(
    n_estimators=400,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)
rf_best.fit(X_train, y_train)

print("✓ All models tuned!")

# ============================================================================
# 5. VALIDATION SET EVALUATION
# ============================================================================
print("\n[5/12] Evaluating models on validation set...")

models = {
    'XGBoost': xgb_best,
    'LightGBM': lgb_best,
    'CatBoost': cat_best,
    'Gradient Boosting': gb_best,
    'Random Forest': rf_best
}

val_results = {}
val_probs = {}

for name, model in models.items():
    pred = model.predict(X_valid)
    prob = model.predict_proba(X_valid)[:, 1]
    
    acc = accuracy_score(y_valid, pred)
    auc = roc_auc_score(y_valid, prob)
    f1 = f1_score(y_valid, pred)
    
    val_results[name] = {'Accuracy': acc, 'ROC-AUC': auc, 'F1-Score': f1}
    val_probs[name] = prob
    
    print(f"{name:20} | Acc: {acc:.4f} | AUC: {auc:.4f} | F1: {f1:.4f}")

best_individual = max(val_results.items(), key=lambda x: x[1]['ROC-AUC'])
print(f"\n✓ Best individual model: {best_individual[0]} (AUC: {best_individual[1]['ROC-AUC']:.4f})")

# ============================================================================
# 6. CALIBRATION
# ============================================================================
print("\n[6/12] Calibrating model probabilities...")

calibrated_models = {}
for name, model in models.items():
    calibrated = CalibratedClassifierCV(model, method='sigmoid', cv=5)
    calibrated.fit(X_train, y_train)
    calibrated_models[name] = calibrated

cal_results = {}
cal_probs = {}

for name, model in calibrated_models.items():
    prob = model.predict_proba(X_valid)[:, 1]
    pred = (prob > 0.5).astype(int)
    
    acc = accuracy_score(y_valid, pred)
    auc = roc_auc_score(y_valid, prob)
    
    cal_results[name] = {'Accuracy': acc, 'ROC-AUC': auc}
    cal_probs[name] = prob
    
    print(f"{name:20} | Acc: {acc:.4f} | AUC: {auc:.4f}")

# ============================================================================
# 7. THRESHOLD OPTIMIZATION
# ============================================================================
print("\n[7/12] Optimizing classification thresholds...")

best_thresholds = {}

for name, probs in cal_probs.items():
    # Find optimal threshold
    precisions, recalls, thresholds = precision_recall_curve(y_valid, probs)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    
    best_thresholds[name] = optimal_threshold
    
    pred = (probs > optimal_threshold).astype(int)
    acc = accuracy_score(y_valid, pred)
    auc = roc_auc_score(y_valid, probs)
    
    print(f"{name:20} | Threshold: {optimal_threshold:.3f} | Acc: {acc:.4f} | AUC: {auc:.4f}")

# ============================================================================
# 8. ADVANCED ENSEMBLE - VOTING CLASSIFIER
# ============================================================================
print("\n[8/12] Creating Voting Classifier...")

# Use calibrated models for voting
voting_clf = VotingClassifier(
    estimators=[
        ('xgb', calibrated_models['XGBoost']),
        ('lgb', calibrated_models['LightGBM']),
        ('cat', calibrated_models['CatBoost']),
        ('gb', calibrated_models['Gradient Boosting']),
        ('rf', calibrated_models['Random Forest']),
    ],
    voting='soft',
    weights=[2, 2, 2, 1.5, 1],
    n_jobs=-1
)

voting_pred_valid = voting_clf.predict(X_valid)
voting_prob_valid = voting_clf.predict_proba(X_valid)[:, 1]

voting_acc = accuracy_score(y_valid, voting_pred_valid)
voting_auc = roc_auc_score(y_valid, voting_prob_valid)

print(f"Voting Classifier (Soft Ensemble)")
print(f"  Accuracy: {voting_acc:.4f}")
print(f"  ROC-AUC: {voting_auc:.4f}")

# ============================================================================
# 9. ADVANCED ENSEMBLE - STACKING CLASSIFIER
# ============================================================================
print("\n[9/12] Creating Stacking Classifier...")

base_models_stack = [
    ('xgb', calibrated_models['XGBoost']),
    ('lgb', calibrated_models['LightGBM']),
    ('rf', calibrated_models['Random Forest']),
]

stacking_clf = StackingClassifier(
    estimators=base_models_stack,
    final_estimator=LogisticRegression(max_iter=1000, random_state=42),
    cv=5,
    n_jobs=-1
)

stacking_clf.fit(X_train, y_train)

stacking_pred_valid = stacking_clf.predict(X_valid)
stacking_prob_valid = stacking_clf.predict_proba(X_valid)[:, 1]

stacking_acc = accuracy_score(y_valid, stacking_pred_valid)
stacking_auc = roc_auc_score(y_valid, stacking_prob_valid)

print(f"Stacking Classifier")
print(f"  Accuracy: {stacking_acc:.4f}")
print(f"  ROC-AUC: {stacking_auc:.4f}")

# ============================================================================
# 10. WEIGHTED AVERAGE ENSEMBLE
# ============================================================================
print("\n[10/12] Creating Weighted Average Ensemble...")

# Weight by ROC-AUC scores
weights = {
    'XGBoost': cal_results['XGBoost']['ROC-AUC'],
    'LightGBM': cal_results['LightGBM']['ROC-AUC'],
    'CatBoost': cal_results['CatBoost']['ROC-AUC'],
    'Gradient Boosting': cal_results['Gradient Boosting']['ROC-AUC'],
    'Random Forest': cal_results['Random Forest']['ROC-AUC'],
}

total_weight = sum(weights.values())
weights = {k: v/total_weight for k, v in weights.items()}

weighted_prob_valid = (
    cal_probs['XGBoost'] * weights['XGBoost'] +
    cal_probs['LightGBM'] * weights['LightGBM'] +
    cal_probs['CatBoost'] * weights['CatBoost'] +
    cal_probs['Gradient Boosting'] * weights['Gradient Boosting'] +
    cal_probs['Random Forest'] * weights['Random Forest']
)

# Optimize threshold for weighted ensemble
precisions, recalls, thresholds = precision_recall_curve(y_valid, weighted_prob_valid)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
optimal_idx = np.argmax(f1_scores)
optimal_threshold_weighted = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

weighted_pred_valid = (weighted_prob_valid > optimal_threshold_weighted).astype(int)
weighted_acc = accuracy_score(y_valid, weighted_pred_valid)
weighted_auc = roc_auc_score(y_valid, weighted_prob_valid)

print(f"Weighted Average Ensemble")
print(f"  Optimal Threshold: {optimal_threshold_weighted:.3f}")
print(f"  Weights: {weights}")
print(f"  Accuracy: {weighted_acc:.4f}")
print(f"  ROC-AUC: {weighted_auc:.4f}")

# ============================================================================
# 11. SELECT BEST ENSEMBLE & FINAL TRAINING
# ============================================================================
print("\n[11/12] Selecting best ensemble and training on full data...")

ensemble_results = {
    'Voting': voting_auc,
    'Stacking': stacking_auc,
    'Weighted Average': weighted_auc,
}

best_ensemble_method = max(ensemble_results, key=ensemble_results.get)
best_ensemble_auc = ensemble_results[best_ensemble_method]

print(f"\n🏆 BEST ENSEMBLE: {best_ensemble_method} (AUC: {best_ensemble_auc:.4f})")

# Train final models on full data
print("\nTraining final models on full dataset...")

final_models = {}

# XGBoost
final_xgb = XGBClassifier(**xgb_grid.best_params_, n_jobs=-1, eval_metric='logloss', random_state=42)
final_xgb.fit(X, y, verbose=0)
final_models['XGBoost'] = final_xgb

# LightGBM
final_lgb = lgb.LGBMClassifier(**lgb_grid.best_params_, n_jobs=-1, verbose=-1, random_state=42)
final_lgb.fit(X, y)
final_models['LightGBM'] = final_lgb

# CatBoost
final_cat = CatBoostClassifier(iterations=400, learning_rate=0.03, depth=7, l2_leaf_reg=3, subsample=0.8, random_state=42, verbose=0)
final_cat.fit(X, y)
final_models['CatBoost'] = final_cat

# Gradient Boosting
final_gb = GradientBoostingClassifier(n_estimators=400, learning_rate=0.03, max_depth=7, subsample=0.8, random_state=42)
final_gb.fit(X, y)
final_models['Gradient Boosting'] = final_gb

# Random Forest
final_rf = RandomForestClassifier(n_estimators=400, max_depth=20, random_state=42, n_jobs=-1)
final_rf.fit(X, y)
final_models['Random Forest'] = final_rf

print("✓ All final models trained!")

# ============================================================================
# 12. GENERATE FINAL PREDICTIONS
# ============================================================================
print("\n[12/12] Generating final predictions...")

# Prepare test data
X_test = test_eng.drop(['id'], axis=1, errors='ignore')
X_test = X_test.fillna(X_test.median())
X_test_scaled = scaler.transform(X_test)
X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns)

# Get test predictions
test_probs = {}

for name, model in final_models.items():
    test_probs[name] = model.predict_proba(X_test)[:, 1]

# Use weighted average ensemble
final_test_prob = (
    test_probs['XGBoost'] * weights['XGBoost'] +
    test_probs['LightGBM'] * weights['LightGBM'] +
    test_probs['CatBoost'] * weights['CatBoost'] +
    test_probs['Gradient Boosting'] * weights['Gradient Boosting'] +
    test_probs['Random Forest'] * weights['Random Forest']
)

# Create submission
submission = pd.DataFrame({
    'id': test_eng['id'],
    'target': final_test_prob
})

submission.to_csv("submission_advanced_final.csv", index=False)

print(f"\n✓ Submission file created: submission_advanced_final.csv")
print(f"Prediction statistics:")
print(submission['target'].describe())

# ============================================================================
# FINAL RESULTS SUMMARY
# ============================================================================
print("\n" + "="*70)
print("FINAL RESULTS SUMMARY")
print("="*70)

print(f"\n📊 INDIVIDUAL MODELS (on Validation Set):")
for name, metrics in sorted(val_results.items(), key=lambda x: x[1]['ROC-AUC'], reverse=True):
    print(f"  {name:20} | Acc: {metrics['Accuracy']:.4f} | AUC: {metrics['ROC-AUC']:.4f} | F1: {metrics['F1-Score']:.4f}")

print(f"\n🔧 CALIBRATED MODELS (on Validation Set):")
for name, metrics in sorted(cal_results.items(), key=lambda x: x[1]['ROC-AUC'], reverse=True):
    print(f"  {name:20} | Acc: {metrics['Accuracy']:.4f} | AUC: {metrics['ROC-AUC']:.4f}")

print(f"\n🎯 ENSEMBLE METHODS (on Validation Set):")
print(f"  Voting Classifier     | Acc: {voting_acc:.4f} | AUC: {voting_auc:.4f}")
print(f"  Stacking Classifier   | Acc: {stacking_acc:.4f} | AUC: {stacking_auc:.4f}")
print(f"  Weighted Average      | Acc: {weighted_acc:.4f} | AUC: {weighted_auc:.4f}")

print(f"\n🏆 BEST ENSEMBLE: {best_ensemble_method}")
print(f"   Validation Accuracy: {max(voting_acc, stacking_acc, weighted_acc):.4f}")
print(f"   Validation ROC-AUC: {best_ensemble_auc:.4f}")

print(f"\n✅ Features: {X_train.shape[1]} engineered features")
print(f"✅ Techniques: Hyperparameter tuning, Calibration, Threshold optimization, Stacking & Voting")
print(f"✅ Final submission: submission_advanced_final.csv")

print("\n" + "="*70)
print("COMPLETE!")
print("="*70)
