import joblib
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("GENERATING SUBMISSION FILE")
print("="*60)

# Load test data
print("\n[1/4] Loading test data...")
test_df = pd.read_csv("test.csv")
test_ids = test_df['id']
X_test = test_df.drop('id', axis=1)

print(f"Test samples: {len(X_test)}")

# Engineer features (same as training)
print("\n[2/4] Engineering features...")
def engineer_features(df):
    df_new = df.copy()
    df_new['age_cholesterol'] = df['Age'] * df['Cholesterol']
    df_new['age_bp'] = df['Age'] * df['BP']
    df_new['cholesterol_bp'] = df['Cholesterol'] * df['BP']
    df_new['max_hr_age'] = df['Max HR'] * df['Age']
    df_new['st_age'] = df['ST depression'] * df['Age']
    df_new['age2'] = df['Age'] ** 2
    df_new['cholesterol2'] = df['Cholesterol'] ** 2
    df_new['bp2'] = df['BP'] ** 2
    df_new['chol_age_ratio'] = df['Cholesterol'] / (df['Age'] + 1)
    df_new['bp_age_ratio'] = df['BP'] / (df['Age'] + 1)
    df_new['hr_age_ratio'] = df['Max HR'] / (df['Age'] + 1)
    df_new['risk_score'] = df['Age'] * 0.25 + df['Cholesterol'] * 0.25 + df['BP'] * 0.20 + df['ST depression'] * 0.30
    df_new['age_chest'] = df['Age'] * df['Chest pain type']
    df_new['chol_vessels'] = df['Cholesterol'] * df['Number of vessels fluro']
    return df_new

# Load training data for median imputation
train_df = pd.read_csv("train.csv")
X_train = train_df.drop(['id', 'Heart Disease'], axis=1)

X_test_eng = engineer_features(X_test).fillna(X_train.median())
print(f"Engineered features: {X_test_eng.shape[1]} columns")

# Load model and scaler
print("\n[3/4] Loading best model...")
model = joblib.load('improved_model.joblib')
scaler = joblib.load('improved_scaler.joblib')

print("Model: Stacking Ensemble (89.62% accuracy)")
print("  - CatBoost")
print("  - XGBoost")
print("  - LightGBM")
print("  - RandomForest")
print("  - Logistic Meta-learner")

# Scale and predict
X_test_scaled = scaler.transform(X_test_eng)
test_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

# Create submission
print("\n[4/4] Creating submission file...")
submission = pd.DataFrame({
    'id': test_ids,
    'Heart Disease': test_pred_proba
})

submission.to_csv("submission_best.csv", index=False)

print(f"\n{'='*60}")
print("✓ Submission file created: 'submission_best.csv'")
print(f"{'='*60}")
print(f"\nPrediction statistics:")
print(submission['Heart Disease'].describe())
print(f"\nTotal predictions: {len(submission)}")
print(f"{'='*60}")
