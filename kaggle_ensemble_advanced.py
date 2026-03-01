import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.base import BaseEstimator, TransformerMixin
from xgboost import XGBClassifier
from collections import Counter
from scipy.stats import skew
import joblib

print("="*60)
print("ADVANCED ENSEMBLE WITH FEATURE ENGINEERING")
print("="*60)

# Load data
print("\n[1/7] Loading data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# Separate features and target
X_train = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train = (train_df['Heart Disease'] == 'Presence').astype(int)
X_test = test_df.drop('id', axis=1)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
print(f"Class distribution: {y_train.value_counts().to_dict()}")

# Custom FrequencyEncoder
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, output_sparse=False, dtype=float, unknown_value=0.0):
        self.output_sparse = output_sparse
        self.dtype = dtype
        self.unknown_value = unknown_value

    def fit(self, X, y=None):
        X = self._to_2d_object(X)
        self.n_features_in_ = X.shape[1]

        self._maps_ = []
        n = X.shape[0]
        for j in range(self.n_features_in_):
            cnt = Counter(X[:, j].tolist())
            self._maps_.append({k: (v / n) for k, v in cnt.items()})
        return self

    def transform(self, X):
        X = self._to_2d_object(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")

        out = np.empty((X.shape[0], self.n_features_in_), dtype=self.dtype)
        for j, mp in enumerate(self._maps_):
            out[:, j] = np.fromiter((mp.get(v, self.unknown_value) for v in X[:, j]), dtype=self.dtype)
        return out

    @staticmethod
    def _to_2d_object(X):
        if hasattr(X, "to_numpy"):
            X = X.to_numpy()
        X = np.asarray(X, dtype=object)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X


# Advanced Feature Engineering
print("\n[2/7] Advanced feature engineering...")

def create_advanced_features(df):
    df_new = df.copy()
    
    # Interaction features
    df_new['age_x_cholesterol'] = df['Age'] * df['Cholesterol']
    df_new['age_x_bp'] = df['Age'] * df['BP']
    df_new['cholesterol_x_bp'] = df['Cholesterol'] * df['BP']
    df_new['max_hr_x_age'] = df['Max HR'] * df['Age']
    df_new['st_depression_x_age'] = df['ST depression'] * df['Age']
    
    # Polynomial features (key variables)
    df_new['age_squared'] = df['Age'] ** 2
    df_new['cholesterol_squared'] = df['Cholesterol'] ** 2
    df_new['bp_squared'] = df['BP'] ** 2
    df_new['max_hr_squared'] = df['Max HR'] ** 2
    
    # Ratio features
    df_new['cholesterol_per_age'] = df['Cholesterol'] / (df['Age'] + 1)
    df_new['bp_per_age'] = df['BP'] / (df['Age'] + 1)
    df_new['max_hr_per_age'] = df['Max HR'] / (df['Age'] + 1)
    df_new['st_depression_per_age'] = df['ST depression'] / (df['Age'] + 1)
    
    # Binning continuous features
    df_new['age_group'] = pd.cut(df['Age'], bins=5, labels=False)
    df_new['cholesterol_group'] = pd.cut(df['Cholesterol'], bins=5, labels=False)
    df_new['bp_group'] = pd.cut(df['BP'], bins=5, labels=False)
    df_new['max_hr_group'] = pd.cut(df['Max HR'], bins=5, labels=False)
    
    # Medical risk score (weighted combination)
    df_new['risk_score'] = (
        df['Age'] * 0.25 + 
        df['Cholesterol'] * 0.25 + 
        df['BP'] * 0.20 + 
        df['Max HR'] * 0.15 +
        df['ST depression'] * 0.15
    )
    
    # Interaction with categorical
    df_new['age_x_chest_pain'] = df['Age'] * df['Chest pain type']
    df_new['cholesterol_x_vessels'] = df['Cholesterol'] * df['Number of vessels fluro']
    
    return df_new

X_train_eng = create_advanced_features(X_train)
X_test_eng = create_advanced_features(X_test)

print(f"Engineered features: {X_train_eng.shape[1]} total")

# Handle missing values
X_train_eng = X_train_eng.fillna(X_train_eng.median())
X_test_eng = X_test_eng.fillna(X_train_eng.median())

# Multiple Scaling Strategies
print("\n[3/7] Multi-scale preprocessing...")

# Standard scaling
scaler_std = StandardScaler()
X_train_std = scaler_std.fit_transform(X_train_eng)
X_test_std = scaler_std.transform(X_test_eng)

# Robust scaling (less sensitive to outliers)
scaler_robust = RobustScaler()
X_train_robust = scaler_robust.fit_transform(X_train_eng)
X_test_robust = scaler_robust.transform(X_test_eng)

# Quantile transformation (makes distributions more Gaussian)
scaler_quantile = QuantileTransformer(output_distribution='normal', random_state=42)
X_train_quantile = scaler_quantile.fit_transform(X_train_eng)
X_test_quantile = scaler_quantile.transform(X_test_eng)

# Frequency encoding
freq_encoder = FrequencyEncoder()
X_train_freq = freq_encoder.fit_transform(X_train)
X_test_freq = freq_encoder.transform(X_test)

# Combine all scaled versions
X_train_combined = np.hstack([
    X_train_std,
    X_train_robust,
    X_train_quantile,
    X_train_freq
])

X_test_combined = np.hstack([
    X_test_std,
    X_test_robust,
    X_test_quantile,
    X_test_freq
])

print(f"Combined feature matrix: {X_train_combined.shape}")

# Build Advanced Stacking Ensemble
print("\n[4/7] Building stacking ensemble with 5 base models...")

# Calculate class weights
scale_pos = len(y_train[y_train==0]) / len(y_train[y_train==1])

# Base Models (Level 0)
base_models = [
    ('catboost', CatBoostClassifier(
        iterations=300,
        depth=8,
        learning_rate=0.03,
        random_state=42,
        verbose=0,
        scale_pos_weight=scale_pos,
        l2_leaf_reg=5
    )),
    ('xgb', XGBClassifier(
        max_depth=8,
        learning_rate=0.03,
        n_estimators=300,
        random_state=42,
        scale_pos_weight=scale_pos,
        verbosity=0,
        subsample=0.8,
        colsample_bytree=0.8
    )),
    ('lgbm', LGBMClassifier(
        max_depth=8,
        learning_rate=0.03,
        n_estimators=300,
        random_state=42,
        scale_pos_weight=scale_pos,
        verbose=-1,
        subsample=0.8,
        colsample_bytree=0.8
    )),
    ('rf', RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced',
        max_features='sqrt'
    )),
    ('gbc', GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=7,
        random_state=42,
        subsample=0.8
    ))
]

# Meta Model (Level 1) - uses predictions from base models
meta_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    C=0.1,
    class_weight='balanced'
)

# Create Stacking Classifier
print("Training stacking classifier...")
stacking_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=5,
    stack_method='predict_proba',
    n_jobs=-1,
    verbose=0
)

# Train on original features (tree models handle raw features well)
print("\n[5/7] Training ensemble on engineered features...")
stacking_clf.fit(X_train_eng, y_train)

# Validate
print("\n[6/7] Validating on training set...")
train_pred = stacking_clf.predict(X_train_eng)
train_pred_proba = stacking_clf.predict_proba(X_train_eng)[:, 1]

train_accuracy = accuracy_score(y_train, train_pred)
train_auc = roc_auc_score(y_train, train_pred_proba)

print(f"✓ Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"✓ Training AUC: {train_auc:.4f}")

from sklearn.metrics import classification_report
print("\nDetailed Classification Report:")
print(classification_report(y_train, train_pred, target_names=['Absence', 'Presence']))

# Cross-validation for robust estimate
print("\n[7/7] Cross-validating...")
from sklearn.model_selection import cross_val_score
cv_scores = cross_val_score(stacking_clf, X_train_eng, y_train, cv=5, scoring='accuracy', n_jobs=-1)
print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Generate predictions for test set
print("\n" + "="*60)
print("GENERATING TEST PREDICTIONS")
print("="*60)
test_pred_proba = stacking_clf.predict_proba(X_test_eng)[:, 1]

# Create submission
submission = pd.read_csv("sample_submission.csv")
submission["Heart Disease"] = test_pred_proba
submission.to_csv("submission_ensemble_advanced.csv", index=False)

print(f"\n✓ Submission saved as 'submission_ensemble_advanced.csv'")
print(f"\nPrediction statistics:")
print(submission['Heart Disease'].describe())

# Save model
joblib.dump(stacking_clf, 'ensemble_advanced_model.joblib')
print(f"✓ Model saved as 'ensemble_advanced_model.joblib'")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
