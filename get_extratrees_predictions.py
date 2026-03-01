import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import joblib

print("="*80)
print("EXTRACTING EXTRATREES MODEL PREDICTIONS")
print("="*80)

# Load data
print("\n[1/4] Loading data...")
test_df = pd.read_csv("test.csv")
X_test = test_df.drop('id', axis=1)
test_ids = test_df['id'].values

print(f"Test set: {X_test.shape}")

# Feature engineering (same as ultra version)
print("\n[2/4] Creating engineered features...")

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
    
    # Log transforms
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
    
    # Multiple risk scores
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
    
    # Categorical interactions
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

X_test_eng = ultra_advanced_features(X_test)
X_test_eng = X_test_eng.fillna(X_test_eng.median())

print(f"Features: {X_test_eng.shape[1]}")

# Load model components
print("\n[3/4] Loading ExtraTrees model...")
components = joblib.load('auc_ultra_optimized_ensemble.joblib')
cal_et = components['models']['et']
scaler_robust = components['scalers']['robust']

# Scale test data
X_test_scaled = scaler_robust.transform(X_test_eng)

# Get ExtraTrees predictions
print("\nGenerating ExtraTrees predictions...")
test_pred_et = cal_et.predict_proba(X_test_scaled)[:, 1]

# Create submission
submission = pd.DataFrame({
    'id': test_ids,
    'Heart Disease': test_pred_et
})

submission.to_csv("submission_extratrees_only.csv", index=False)

print(f"\n{'='*80}")
print(f"EXTRATREES MODEL PREDICTIONS")
print(f"{'='*80}")
print(f"✓ Saved: submission_extratrees_only.csv")
print(f"\nPrediction Statistics:")
print(submission['Heart Disease'].describe())
print(f"{'='*80}\n")
