import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Load data
train = pd.read_csv('train.csv')

# All feature engineering functions
def create_interaction_features(df):
    """Create interaction features between important variables"""
    df_new = df.copy()
    
    # Age interactions
    df_new['Age_BP'] = df_new['Age'] * df_new['BP']
    df_new['Age_Cholesterol'] = df_new['Age'] * df_new['Cholesterol']
    df_new['Age_MaxHR'] = df_new['Age'] * df_new['Max HR']
    df_new['Age_STdepression'] = df_new['Age'] * df_new['ST depression']
    
    # Sex interactions
    df_new['Sex_Age'] = df_new['Sex'] * df_new['Age']
    df_new['Sex_ChestPain'] = df_new['Sex'] * df_new['Chest pain type']
    df_new['Sex_BP'] = df_new['Sex'] * df_new['BP']
    df_new['Sex_Cholesterol'] = df_new['Sex'] * df_new['Cholesterol']
    
    # Exercise angina
    df_new['Angina_STdep'] = df_new['Exercise angina'] * df_new['ST depression']
    df_new['Angina_MaxHR'] = df_new['Exercise angina'] * df_new['Max HR']
    df_new['Angina_ChestPain'] = df_new['Exercise angina'] * df_new['Chest pain type']
    df_new['Angina_Age'] = df_new['Exercise angina'] * df_new['Age']
    
    # Other interactions
    df_new['BP_Cholesterol'] = df_new['BP'] * df_new['Cholesterol']
    df_new['STdep_Slope'] = df_new['ST depression'] * df_new['Slope of ST']
    df_new['STdep_Vessels'] = df_new['ST depression'] * df_new['Number of vessels fluro']
    df_new['STdep_MaxHR'] = df_new['ST depression'] * df_new['Max HR']
    df_new['Thallium_Vessels'] = df_new['Thallium'] * df_new['Number of vessels fluro']
    df_new['Thallium_ChestPain'] = df_new['Thallium'] * df_new['Chest pain type']
    df_new['Thallium_STdep'] = df_new['Thallium'] * df_new['ST depression']
    df_new['EKG_Age'] = df_new['EKG results'] * df_new['Age']
    df_new['EKG_STdep'] = df_new['EKG results'] * df_new['ST depression']
    
    return df_new

def create_polynomial_features(df):
    df_new = df.copy()
    df_new['Age_squared'] = df_new['Age'] ** 2
    df_new['BP_squared'] = df_new['BP'] ** 2
    df_new['Cholesterol_squared'] = df_new['Cholesterol'] ** 2
    df_new['MaxHR_squared'] = df_new['Max HR'] ** 2
    df_new['STdepression_squared'] = df_new['ST depression'] ** 2
    df_new['Age_cubed'] = df_new['Age'] ** 3
    df_new['Age_sqrt'] = np.sqrt(df_new['Age'])
    df_new['BP_sqrt'] = np.sqrt(df_new['BP'])
    df_new['Cholesterol_sqrt'] = np.sqrt(df_new['Cholesterol'])
    df_new['MaxHR_sqrt'] = np.sqrt(df_new['Max HR'])
    df_new['Age_log'] = np.log1p(df_new['Age'])
    df_new['BP_log'] = np.log1p(df_new['BP'])
    df_new['Cholesterol_log'] = np.log1p(df_new['Cholesterol'])
    df_new['STdepression_log'] = np.log1p(df_new['ST depression'])
    return df_new

def create_medical_features(df):
    df_new = df.copy()
    df_new['Age_group'] = pd.cut(df_new['Age'], bins=[0, 40, 50, 60, np.inf], labels=[0, 1, 2, 3]).astype(int)
    df_new['Age_high_risk'] = (df_new['Age'] > 55).astype(int)
    df_new['BP_category'] = pd.cut(df_new['BP'], bins=[0, 120, 130, 140, 180, np.inf], labels=[0, 1, 2, 3, 4]).astype(int)
    df_new['BP_high'] = (df_new['BP'] > 140).astype(int)
    df_new['BP_very_high'] = (df_new['BP'] > 180).astype(int)
    df_new['Cholesterol_category'] = pd.cut(df_new['Cholesterol'], bins=[0, 200, 240, np.inf], labels=[0, 1, 2]).astype(int)
    df_new['Cholesterol_high'] = (df_new['Cholesterol'] > 240).astype(int)
    df_new['MaxHR_expected'] = 220 - df_new['Age']
    df_new['MaxHR_ratio'] = df_new['Max HR'] / df_new['MaxHR_expected']
    df_new['MaxHR_deficit'] = df_new['MaxHR_expected'] - df_new['Max HR']
    df_new['MaxHR_below_expected'] = (df_new['MaxHR_ratio'] < 0.85).astype(int)
    df_new['CV_risk_score'] = ((df_new['Age'] / 77) * 0.25 + (df_new['BP'] / 200) * 0.15 + 
                                (df_new['Cholesterol'] / 400) * 0.15 + (df_new['ST depression'] / 7) * 0.2 + 
                                (df_new['Exercise angina']) * 0.15 + (df_new['Number of vessels fluro'] / 3) * 0.1)
    df_new['Ischemia_indicator'] = ((df_new['Exercise angina'] == 1) & (df_new['ST depression'] > 1)).astype(int)
    df_new['Severe_ischemia'] = ((df_new['Exercise angina'] == 1) & (df_new['ST depression'] > 2) & 
                                  (df_new['Number of vessels fluro'] > 0)).astype(int)
    df_new['Risk_factors_count'] = ((df_new['Age'] > 55).astype(int) + (df_new['BP'] > 140).astype(int) + 
                                     (df_new['Cholesterol'] > 240).astype(int) + (df_new['FBS over 120'] == 1).astype(int) + 
                                     (df_new['Exercise angina'] == 1).astype(int) + (df_new['ST depression'] > 1).astype(int) + 
                                     (df_new['Number of vessels fluro'] > 0).astype(int))
    df_new['STdep_severity'] = pd.cut(df_new['ST depression'], bins=[-0.1, 0, 1, 2, np.inf], labels=[0, 1, 2, 3]).astype(int)
    df_new['STdep_significant'] = (df_new['ST depression'] > 1).astype(int)
    df_new['Vessel_disease_severe'] = (df_new['Number of vessels fluro'] >= 2).astype(int)
    df_new['Vessel_disease_any'] = (df_new['Number of vessels fluro'] > 0).astype(int)
    df_new['Thallium_abnormal'] = (df_new['Thallium'] != 3).astype(int)
    df_new['Thallium_reversible'] = (df_new['Thallium'] == 7).astype(int)
    df_new['Thallium_fixed'] = (df_new['Thallium'] == 6).astype(int)
    df_new['ChestPain_severity'] = df_new['Chest pain type'] * (1 + df_new['Exercise angina'])
    df_new['ChestPain_typical'] = (df_new['Chest pain type'] == 4).astype(int)
    df_new['EKG_abnormal'] = (df_new['EKG results'] != 0).astype(int)
    df_new['Metabolic_syndrome'] = ((df_new['BP'] > 130) & (df_new['FBS over 120'] == 1) & (df_new['Cholesterol'] > 200)).astype(int)
    df_new['Age_BP_risk'] = (df_new['Age'] / 77) * (df_new['BP'] / 200)
    df_new['Age_Chol_risk'] = (df_new['Age'] / 77) * (df_new['Cholesterol'] / 400)
    return df_new

def create_binned_features(df):
    df_new = df.copy()
    df_new['Age_quartile'] = pd.qcut(df_new['Age'], q=4, duplicates='drop').cat.codes
    df_new['BP_quartile'] = pd.qcut(df_new['BP'], q=4, duplicates='drop').cat.codes
    df_new['Cholesterol_quartile'] = pd.qcut(df_new['Cholesterol'], q=4, duplicates='drop').cat.codes
    df_new['MaxHR_quartile'] = pd.qcut(df_new['Max HR'], q=4, duplicates='drop').cat.codes
    df_new['Age_decile'] = pd.qcut(df_new['Age'], q=10, duplicates='drop').cat.codes
    df_new['BP_decile'] = pd.qcut(df_new['BP'], q=10, duplicates='drop').cat.codes
    return df_new

# Apply all feature engineering
print("Testing full pipeline...")
print("Starting with shape:", train.shape)

train_engineered = train.copy()

print("\n1. Creating interaction features...")
train_engineered = create_interaction_features(train_engineered)
print(f"  Shape after: {train_engineered.shape}")

print("\n2. Creating polynomial features...")
train_engineered = create_polynomial_features(train_engineered)
print(f"  Shape after: {train_engineered.shape}")

print("\n3. Creating medical features...")
train_engineered = create_medical_features(train_engineered)
print(f"  Shape after: {train_engineered.shape}")

print("\n4. Creating binned features...")
train_engineered = create_binned_features(train_engineered)
print(f"  Shape after: {train_engineered.shape}")

print("\n✓ All features created successfully!")
print(f"Final shape: {train_engineered.shape}")
print(f"New features added: {train_engineered.shape[1] - train.shape[1]}")
