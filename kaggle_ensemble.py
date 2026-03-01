import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.base import BaseEstimator, TransformerMixin
from xgboost import XGBClassifier
from collections import Counter
import joblib

# Load data
print("Loading data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# Separate features and target
X_train = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train = train_df['Heart Disease']
X_test = test_df.drop('id', axis=1)

# Encode target (Presence=1, Absence=0)
y_train = (y_train == 'Presence').astype(int)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
print(f"Class distribution:\n{y_train.value_counts()}")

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

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(getattr(self, "n_features_in_", 0))]
        return np.asarray([f"freq__{f}" for f in input_features], dtype=object)

    @staticmethod
    def _to_2d_object(X):
        if hasattr(X, "to_numpy"):
            X = X.to_numpy()
        X = np.asarray(X, dtype=object)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X


# Preprocessing
print("\nPreprocessing data...")
X_train = X_train.fillna(X_train.mean())
X_test = X_test.fillna(X_train.mean())

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Apply frequency encoding
print("Encoding categorical features...")
freq_encoder = FrequencyEncoder()
X_train_freq = freq_encoder.fit_transform(X_train)
X_test_freq = freq_encoder.transform(X_test)

# Combine scaled + frequency encoded features
X_train_combined = np.hstack([X_train_scaled, X_train_freq])
X_test_combined = np.hstack([X_test_scaled, X_test_freq])

print(f"Combined feature shape: {X_train_combined.shape}")

# Build ensemble with multiple models
print("\nBuilding ensemble models...")

# Model 1: CatBoost
print("Training CatBoost...")
catboost_model = CatBoostClassifier(
    iterations=200,
    depth=7,
    learning_rate=0.05,
    random_state=42,
    verbose=0,
    scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1])
)
catboost_model.fit(X_train, y_train)

# Model 2: XGBoost
print("Training XGBoost...")
xgb_model = XGBClassifier(
    max_depth=7,
    learning_rate=0.05,
    n_estimators=200,
    random_state=42,
    scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]),
    verbosity=0
)
xgb_model.fit(X_train, y_train)

# Model 3: Random Forest
print("Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)
rf_model.fit(X_train, y_train)

# Model 4: Logistic Regression (on scaled features)
print("Training Logistic Regression...")
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight='balanced'
)
lr_model.fit(X_train_scaled, y_train)

# Voting Classifier
print("\nCreating voting ensemble...")
voting_clf = VotingClassifier(
    estimators=[
        ('catboost', catboost_model),
        ('xgb', xgb_model),
        ('rf', rf_model),
        ('lr', lr_model)
    ],
    voting='soft'
)

# Fit the voting classifier
print("Fitting voting classifier...")
voting_clf.fit(X_train, y_train)

# Validate on training set
print("\nValidating ensemble...")
train_pred_proba = voting_clf.predict_proba(X_train)[:, 1]
train_auc = roc_auc_score(y_train, train_pred_proba)
print(f"Training AUC: {train_auc:.4f}")

# Generate predictions for test set
print("\nGenerating test predictions...")
test_pred_proba = voting_clf.predict_proba(X_test)[:, 1]

# Create submission
print("\nCreating submission...")
submission = pd.read_csv("sample_submission.csv")
submission["Heart Disease"] = test_pred_proba
submission.to_csv("submission_ensemble.csv", index=False)

print("✓ Submission saved as 'submission_ensemble.csv'")
print(f"Predictions summary:\n{submission['Heart Disease'].describe()}")

# Save the ensemble model
joblib.dump(voting_clf, 'ensemble_model.joblib')
print("✓ Ensemble model saved as 'ensemble_model.joblib'")
