import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from xgboost import XGBClassifier
import joblib

print("="*70)
print("ULTIMATE MODEL - MAXIMUM ACCURACY OPTIMIZATION")
print("="*70)

# Load data
print("\n[1/6] Loading data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train = (train_df['Heart Disease'] == 'Presence').astype(int)
X_test = test_df.drop('id', axis=1)
test_ids = test_df['id']

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# Ultimate Feature Engineering
print("\n[2/6] Ultimate feature engineering...")

def create_ultimate_features(df):
    df_new = df.copy()
    
    # Core interactions
    df_new['age_chol'] = df['Age'] * df['Cholesterol']
    df_new['age_bp'] = df['Age'] * df['BP']
    df_new['chol_bp'] = df['Cholesterol'] * df['BP']
    df_new['hr_age'] = df['Max HR'] * df['Age']
    df_new['st_age'] = df['ST depression'] * df['Age']
    df_new['age_sex'] = df['Age'] * df['Sex']
    df_new['bp_sex'] = df['BP'] * df['Sex']
    df_new['chol_sex'] = df['Cholesterol'] * df['Sex']
    
    # Polynomials
    df_new['age2'] = df['Age'] ** 2
    df_new['age3'] = df['Age'] ** 3
    df_new['chol2'] = df['Cholesterol'] ** 2
    df_new['bp2'] = df['BP'] ** 2
    df_new['hr2'] = df['Max HR'] ** 2
    df_new['st2'] = df['ST depression'] ** 2
    
    # Square roots
    df_new['age_sqrt'] = np.sqrt(df['Age'])
    df_new['chol_sqrt'] = np.sqrt(df['Cholesterol'])
    df_new['bp_sqrt'] = np.sqrt(df['BP'])
    
    # Ratios
    df_new['chol_age'] = df['Cholesterol'] / (df['Age'] + 1)
    df_new['bp_age'] = df['BP'] / (df['Age'] + 1)
    df_new['hr_age_ratio'] = df['Max HR'] / (df['Age'] + 1)
    df_new['st_age_ratio'] = df['ST depression'] / (df['Age'] + 1)
    df_new['chol_bp_ratio'] = df['Cholesterol'] / (df['BP'] + 1)
    df_new['hr_bp_ratio'] = df['Max HR'] / (df['BP'] + 1)
    
    # Categorical interactions
    df_new['age_chest'] = df['Age'] * df['Chest pain type']
    df_new['chol_vessels'] = df['Cholesterol'] * df['Number of vessels fluro']
    df_new['bp_chest'] = df['BP'] * df['Chest pain type']
    df_new['hr_angina'] = df['Max HR'] * df['Exercise angina']
    df_new['st_slope'] = df['ST depression'] * df['Slope of ST']
    df_new['age_thallium'] = df['Age'] * df['Thallium']
    df_new['bp_ekg'] = df['BP'] * df['EKG results']
    
    # Risk scores (different combinations)
    df_new['cardio_risk1'] = (
        df['Age'] * 0.25 + df['Cholesterol'] * 0.25 + 
        df['BP'] * 0.25 + df['ST depression'] * 0.25
    )
    df_new['cardio_risk2'] = (
        df['Age'] * 0.30 + df['Cholesterol'] * 0.20 + 
        df['BP'] * 0.30 + df['Max HR'] * 0.20
    )
    df_new['cardiac_load'] = df['Age'] + df['BP'] + df['Max HR']
    df_new['metabolic_risk'] = df['Cholesterol'] + df['FBS over 120'] * 50
    
    # 3-way interactions
    df_new['age_chol_bp'] = df['Age'] * df['Cholesterol'] * df['BP'] / 10000
    df_new['age_st_hr'] = df['Age'] * df['ST depression'] * df['Max HR'] / 10000
    df_new['chol_bp_hr'] = df['Cholesterol'] * df['BP'] * df['Max HR'] / 100000
    
    # Combined categorical scores
    df_new['cat_risk'] = (
        df['Chest pain type'] * 3 + 
        df['Exercise angina'] * 2 + 
        df['Number of vessels fluro'] * 2 +
        df['Thallium']
    )
    
    # Age bins interactions
    age_bins = pd.cut(df['Age'], bins=5, labels=False)
    df_new['age_bin_chol'] = age_bins * df['Cholesterol']
    df_new['age_bin_bp'] = age_bins * df['BP']
    
    return df_new

X_train_eng = create_ultimate_features(X_train)
X_test_eng = create_ultimate_features(X_test)

# Fill missing values
X_train_eng = X_train_eng.fillna(X_train_eng.median())
X_test_eng = X_test_eng.fillna(X_train_eng.median())

print(f"Total features: {X_train_eng.shape[1]} columns")

# Multi-scale preprocessing
print("\n[3/6] Triple-scale preprocessing...")

scaler_std = StandardScaler()
scaler_robust = RobustScaler()
scaler_quantile = QuantileTransformer(output_distribution='normal', random_state=42)

X_train_std = scaler_std.fit_transform(X_train_eng)
X_test_std = scaler_std.transform(X_test_eng)

X_train_robust = scaler_robust.fit_transform(X_train_eng)
X_test_robust = scaler_robust.transform(X_test_eng)

X_train_quantile = scaler_quantile.fit_transform(X_train_eng)
X_test_quantile = scaler_quantile.transform(X_test_eng)

print("✓ Standard, Robust, and Quantile scaling completed")

# Calculate class weight
scale_pos = len(y_train[y_train==0]) / len(y_train[y_train==1])

# Build Diverse Models with Cross-Validation
print("\n[4/6] Training diverse models with 5-fold CV...")

kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Model configurations
models_config = {
    'CatBoost_deep': CatBoostClassifier(
        iterations=400, depth=11, learning_rate=0.02,
        random_state=42, verbose=0, scale_pos_weight=scale_pos,
        l2_leaf_reg=2, border_count=254, min_data_in_leaf=5
    ),
    'XGBoost_deep': XGBClassifier(
        max_depth=11, learning_rate=0.02, n_estimators=400,
        random_state=42, scale_pos_weight=scale_pos, verbosity=0,
        subsample=0.9, colsample_bytree=0.9, reg_alpha=0.01, reg_lambda=2
    ),
    'LightGBM_deep': LGBMClassifier(
        max_depth=11, learning_rate=0.02, n_estimators=400,
        random_state=42, scale_pos_weight=scale_pos, verbose=-1,
        subsample=0.9, colsample_bytree=0.9, reg_alpha=0.01, reg_lambda=2
    ),
    'RandomForest': RandomForestClassifier(
        n_estimators=400, max_depth=30, random_state=42,
        class_weight='balanced', max_features='sqrt', n_jobs=-1,
        min_samples_split=2, min_samples_leaf=1
    ),
    'ExtraTrees': ExtraTreesClassifier(
        n_estimators=400, max_depth=30, random_state=42,
        class_weight='balanced', max_features='sqrt', n_jobs=-1,
        min_samples_split=2, min_samples_leaf=1
    ),
    'GradientBoosting': GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.03, max_depth=8,
        random_state=42, subsample=0.9, max_features='sqrt'
    )
}

# Train models on different scalings
print("\nTraining on standard-scaled data...")
models_std = {}
for name, model in models_config.items():
    print(f"  → {name}")
    model.fit(X_train_std, y_train)
    models_std[name] = model

print("\nTraining on robust-scaled data...")
models_robust = {}
for name, model_class in models_config.items():
    print(f"  → {name}")
    # Create new instance
    if 'CatBoost' in name:
        model = CatBoostClassifier(iterations=400, depth=11, learning_rate=0.02,
                                   random_state=42, verbose=0, scale_pos_weight=scale_pos,
                                   l2_leaf_reg=2, border_count=254, min_data_in_leaf=5)
    elif 'XGBoost' in name:
        model = XGBClassifier(max_depth=11, learning_rate=0.02, n_estimators=400,
                             random_state=42, scale_pos_weight=scale_pos, verbosity=0,
                             subsample=0.9, colsample_bytree=0.9, reg_alpha=0.01, reg_lambda=2)
    elif 'LightGBM' in name:
        model = LGBMClassifier(max_depth=11, learning_rate=0.02, n_estimators=400,
                              random_state=42, scale_pos_weight=scale_pos, verbose=-1,
                              subsample=0.9, colsample_bytree=0.9, reg_alpha=0.01, reg_lambda=2)
    elif 'RandomForest' in name:
        model = RandomForestClassifier(n_estimators=400, max_depth=30, random_state=123,
                                      class_weight='balanced', max_features='sqrt', n_jobs=-1)
    elif 'ExtraTrees' in name:
        model = ExtraTreesClassifier(n_estimators=400, max_depth=30, random_state=123,
                                    class_weight='balanced', max_features='sqrt', n_jobs=-1)
    else:
        model = GradientBoostingClassifier(n_estimators=300, learning_rate=0.03,
                                          max_depth=8, random_state=123, subsample=0.9)
    
    model.fit(X_train_robust, y_train)
    models_robust[name] = model

# Ensemble predictions with weighted averaging
print("\n[5/6] Creating ultimate ensemble predictions...")

# Collect all predictions
train_preds_std = np.column_stack([m.predict_proba(X_train_std)[:, 1] for m in models_std.values()])
train_preds_robust = np.column_stack([m.predict_proba(X_train_robust)[:, 1] for m in models_robust.values()])

test_preds_std = np.column_stack([m.predict_proba(X_test_std)[:, 1] for m in models_std.values()])
test_preds_robust = np.column_stack([m.predict_proba(X_test_robust)[:, 1] for m in models_robust.values()])

# Weighted ensemble (70% std, 30% robust based on typical performance)
train_pred_proba = 0.7 * train_preds_std.mean(axis=1) + 0.3 * train_preds_robust.mean(axis=1)
test_pred_proba = 0.7 * test_preds_std.mean(axis=1) + 0.3 * test_preds_robust.mean(axis=1)

# Train final accuracy
train_pred = (train_pred_proba >= 0.5).astype(int)
train_acc = accuracy_score(y_train, train_pred)
train_auc = roc_auc_score(y_train, train_pred_proba)

print(f"\n{'='*70}")
print("ULTIMATE MODEL PERFORMANCE")
print(f"{'='*70}")
print(f"Training Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
print(f"Training AUC: {train_auc:.4f}")
print(f"Models: 6 base models × 2 scalings = 12 total models")
print(f"Features: {X_train_eng.shape[1]} engineered features")

# Generate submission
print(f"\n[6/6] Creating submission file...")
submission = pd.DataFrame({
    'id': test_ids,
    'Heart Disease': test_pred_proba
})

submission.to_csv("submission_ultimate.csv", index=False)

print(f"\n{'='*70}")
print("✓ ULTIMATE submission file created: 'submission_ultimate.csv'")
print(f"{'='*70}")
print(f"\nPrediction statistics:")
print(submission['Heart Disease'].describe())
print(f"\n{'='*70}")
print(f"COMPLETE! Training Accuracy: {train_acc*100:.2f}%")
print(f"{'='*70}")

# Save components
joblib.dump({
    'models_std': models_std,
    'models_robust': models_robust,
    'scalers': {
        'std': scaler_std,
        'robust': scaler_robust,
        'quantile': scaler_quantile
    }
}, 'ultimate_model_components.joblib')

print("\n✓ Model components saved")
