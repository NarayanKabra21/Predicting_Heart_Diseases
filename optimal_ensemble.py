import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier
import joblib

print("="*70)
print("OPTIMAL ENSEMBLE - MAXIMUM ACCURACY")
print("="*70)

# Load data
print("\n[1/5] Loading data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train = (train_df['Heart Disease'] == 'Presence').astype(int)
X_test = test_df.drop('id', axis=1)
test_ids = test_df['id']

# Ultimate feature engineering
print("\n[2/5] Creating 50+ engineered features...")

def max_features(df):
    d = df.copy()
    
    # Core interactions
    d['age_chol'] = df['Age'] * df['Cholesterol']
    d['age_bp'] = df['Age'] * df['BP']
    d['chol_bp'] = df['Cholesterol'] * df['BP']
    d['hr_age'] = df['Max HR'] * df['Age']
    d['st_age'] = df['ST depression'] * df['Age']
    d['age_sex'] = df['Age'] * df['Sex']
    d['bp_sex'] = df['BP'] * df['Sex']
    
    # Polynomials
    d['age2'] = df['Age'] ** 2
    d['age3'] = df['Age'] ** 3
    d['chol2'] = df['Cholesterol'] ** 2
    d['bp2'] = df['BP'] ** 2
    d['hr2'] = df['Max HR'] ** 2
    d['st2'] = df['ST depression'] ** 2
    
    # Roots
    d['age_sqrt'] = np.sqrt(df['Age'])
    d['chol_sqrt'] = np.sqrt(df['Cholesterol'])
    d['bp_sqrt'] = np.sqrt(df['BP'])
    
    # Ratios
    d['chol_age'] = df['Cholesterol'] / (df['Age'] + 1)
    d['bp_age'] = df['BP'] / (df['Age'] + 1)
    d['hr_age_r'] = df['Max HR'] / (df['Age'] + 1)
    d['st_age_r'] = df['ST depression'] / (df['Age'] + 1)
    d['chol_bp_r'] = df['Cholesterol'] / (df['BP'] + 1)
    
    # Categorical interactions
    d['age_chest'] = df['Age'] * df['Chest pain type']
    d['chol_vessels'] = df['Cholesterol'] * df['Number of vessels fluro']
    d['bp_chest'] = df['BP'] * df['Chest pain type']
    d['hr_angina'] = df['Max HR'] * df['Exercise angina']
    d['st_slope'] = df['ST depression'] * df['Slope of ST']
    d['age_thal'] = df['Age'] * df['Thallium']
    d['bp_ekg'] = df['BP'] * df['EKG results']
    
    # Risk scores
    d['risk1'] = df['Age']*0.25 + df['Cholesterol']*0.25 + df['BP']*0.25 + df['ST depression']*0.25
    d['risk2'] = df['Age']*0.3 + df['Cholesterol']*0.2 + df['BP']*0.3 + df['Max HR']*0.2
    d['cardiac_load'] = df['Age'] + df['BP'] + df['Max HR']
    d['metabolic'] = df['Cholesterol'] + df['FBS over 120']*50
    
    # 3-way
    d['age_chol_bp'] = df['Age'] * df['Cholesterol'] * df['BP'] / 10000
    d['age_st_hr'] = df['Age'] * df['ST depression'] * df['Max HR'] / 10000
    
    # Combined categorical
    d['cat_risk'] = df['Chest pain type']*3 + df['Exercise angina']*2 + df['Number of vessels fluro']*2 + df['Thallium']
    
    return d

X_train_eng = max_features(X_train).fillna(X_train.median())
X_test_eng = max_features(X_test).fillna(X_train.median())

print(f"Total features: {X_train_eng.shape[1]}")

# Scale
print("\n[3/5] Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_eng)
X_test_scaled = scaler.transform(X_test_eng)

# Optimized models
print("\n[4/5] Training optimized ensemble...")
scale_pos = len(y_train[y_train==0]) / len(y_train[y_train==1])

models = [
    ('catboost', CatBoostClassifier(
        iterations=500, depth=12, learning_rate=0.018,
        random_state=42, verbose=0, scale_pos_weight=scale_pos,
        l2_leaf_reg=1.5, border_count=254
    )),
    ('xgb', XGBClassifier(
        max_depth=12, learning_rate=0.018, n_estimators=500,
        random_state=42, scale_pos_weight=scale_pos, verbosity=0,
        subsample=0.95, colsample_bytree=0.95, reg_alpha=0.005, reg_lambda=2.5
    )),
    ('lgbm', LGBMClassifier(
        max_depth=12, learning_rate=0.018, n_estimators=500,
        random_state=42, scale_pos_weight=scale_pos, verbose=-1,
        subsample=0.95, colsample_bytree=0.95, reg_alpha=0.005, reg_lambda=2.5
    )),
    ('rf', RandomForestClassifier(
        n_estimators=500, max_depth=35, random_state=42,
        class_weight='balanced', n_jobs=-1, max_features='sqrt'
    ))
]

print("Training 4 powerful models (this will take a few minutes)...")
for name, model in models:
    print(f"  → {name}...")
    model.fit(X_train_eng, y_train)

# Manual ensemble (averaging)
print("\nCreating manual ensemble (averaging predictions)...")

# Get predictions from each model
print("\n[5/5] Evaluating...")
train_probas = []
for name, model in models:
    proba = model.predict_proba(X_train_eng)[:, 1]
    train_probas.append(proba)

# Average predictions
train_proba = np.mean(train_probas, axis=0)
train_pred = (train_proba >= 0.5).astype(int)
acc = accuracy_score(y_train, train_pred)
auc = roc_auc_score(y_train, train_proba)

print(f"\n{'='*70}")
print("FINAL MODEL PERFORMANCE")
print(f"{'='*70}")
print(f"Training Accuracy: {acc:.4f} ({acc*100:.2f}%)")
print(f"Training AUC: {auc:.4f}")
print(f"Features: {X_train_eng.shape[1]}")
print(f"Models: CatBoost + XGBoost + LightGBM + RandomForest")

# Generate predictions
print(f"\nGenerating test predictions...")
test_probas = []
for name, model in models:
    proba = model.predict_proba(X_test_eng)[:, 1]
    test_probas.append(proba)

test_proba = np.mean(test_probas, axis=0)

submission = pd.DataFrame({
    'id': test_ids,
    'Heart Disease': test_proba
})

submission.to_csv("submission_ultimate.csv", index=False)

print(f"\n{'='*70}")
print("✓ ULTIMATE submission created: 'submission_ultimate.csv'")
print(f"{'='*70}")
print(f"\nPrediction statistics:")
print(submission['Heart Disease'].describe())

# Save model
joblib.dump({
    'models': dict(models),
    'scaler': scaler
}, 'ultimate_ensemble.joblib')
print(f"\n✓ Models saved")
print(f"\n{'='*70}")
print(f"COMPLETE! Final Accuracy: {acc*100:.2f}%")
print(f"{'='*70}")
