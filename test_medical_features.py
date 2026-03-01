import pandas as pd
import numpy as np

train = pd.read_csv('train.csv')

def create_medical_features(df):
    """Create domain-specific medical features based on clinical knowledge"""
    df_new = df.copy()
    
    try:
        # Age risk groups (risk increases with age)
        df_new['Age_group'] = pd.cut(df_new['Age'], 
                                      bins=[0, 40, 50, 60, np.inf],
                                      labels=[0, 1, 2, 3])
        df_new['Age_group'] = df_new['Age_group'].astype(int)
        df_new['Age_high_risk'] = (df_new['Age'] > 55).astype(int)
        print("✓ Age features")
        
        # BP categories (based on hypertension stages)
        df_new['BP_category'] = pd.cut(df_new['BP'],
                                        bins=[0, 120, 130, 140, 180, np.inf],
                                        labels=[0, 1, 2, 3, 4])
        df_new['BP_category'] = df_new['BP_category'].astype(int)
        df_new['BP_high'] = (df_new['BP'] > 140).astype(int)
        df_new['BP_very_high'] = (df_new['BP'] > 180).astype(int)
        print("✓ BP features")
        
        # Cholesterol categories
        df_new['Cholesterol_category'] = pd.cut(df_new['Cholesterol'],
                                                 bins=[0, 200, 240, np.inf],
                                                 labels=[0, 1, 2])
        df_new['Cholesterol_category'] = df_new['Cholesterol_category'].astype(int)
        df_new['Cholesterol_high'] = (df_new['Cholesterol'] > 240).astype(int)
        print("✓ Cholesterol features")
        
        # Maximum Heart Rate features (220 - Age is theoretical max)
        df_new['MaxHR_expected'] = 220 - df_new['Age']
        df_new['MaxHR_ratio'] = df_new['Max HR'] / df_new['MaxHR_expected']
        df_new['MaxHR_deficit'] = df_new['MaxHR_expected'] - df_new['Max HR']
        df_new['MaxHR_below_expected'] = (df_new['MaxHR_ratio'] < 0.85).astype(int)
        print("✓ MaxHR features")
        
        # Cardiovascular risk score (simplified composite)
        df_new['CV_risk_score'] = (
            (df_new['Age'] / 77) * 0.25 +
            (df_new['BP'] / 200) * 0.15 +
            (df_new['Cholesterol'] / 400) * 0.15 +
            (df_new['ST depression'] / 7) * 0.2 +
            (df_new['Exercise angina']) * 0.15 +
            (df_new['Number of vessels fluro'] / 3) * 0.1
        )
        print("✓ CV risk score")
        
        # Ischemia indicators
        df_new['Ischemia_indicator'] = (
            (df_new['Exercise angina'] == 1) & 
            (df_new['ST depression'] > 1)
        ).astype(int)
        
        df_new['Severe_ischemia'] = (
            (df_new['Exercise angina'] == 1) & 
            (df_new['ST depression'] > 2) &
            (df_new['Number of vessels fluro'] > 0)
        ).astype(int)
        print("✓ Ischemia indicators")
        
        # Multiple risk factors count
        df_new['Risk_factors_count'] = (
            (df_new['Age'] > 55).astype(int) +
            (df_new['BP'] > 140).astype(int) +
            (df_new['Cholesterol'] > 240).astype(int) +
            (df_new['FBS over 120'] == 1).astype(int) +
            (df_new['Exercise angina'] == 1).astype(int) +
            (df_new['ST depression'] > 1).astype(int) +
            (df_new['Number of vessels fluro'] > 0).astype(int)
        )
        print("✓ Risk factors count")
        
        # ST depression severity
        df_new['STdep_severity'] = pd.cut(df_new['ST depression'],
                                           bins=[-0.1, 0, 1, 2, np.inf],
                                           labels=[0, 1, 2, 3])
        df_new['STdep_severity'] = df_new['STdep_severity'].astype(int)
        df_new['STdep_significant'] = (df_new['ST depression'] > 1).astype(int)
        print("✓ ST depression severity")
        
        # Vessel disease severity
        df_new['Vessel_disease_severe'] = (df_new['Number of vessels fluro'] >= 2).astype(int)
        df_new['Vessel_disease_any'] = (df_new['Number of vessels fluro'] > 0).astype(int)
        print("✓ Vessel disease")
        
        # Thallium abnormality
        df_new['Thallium_abnormal'] = (df_new['Thallium'] != 3).astype(int)
        df_new['Thallium_reversible'] = (df_new['Thallium'] == 7).astype(int)
        df_new['Thallium_fixed'] = (df_new['Thallium'] == 6).astype(int)
        print("✓ Thallium features")
        
        # Combined chest pain and angina indicator
        df_new['ChestPain_severity'] = df_new['Chest pain type'] * (1 + df_new['Exercise angina'])
        df_new['ChestPain_typical'] = (df_new['Chest pain type'] == 4).astype(int)
        print("✓ Chest pain features")
        
        # EKG abnormality
        df_new['EKG_abnormal'] = (df_new['EKG results'] != 0).astype(int)
        print("✓ EKG features")
        
        # Metabolic indicator
        df_new['Metabolic_syndrome'] = (
            (df_new['BP'] > 130) &
            (df_new['FBS over 120'] == 1) &
            (df_new['Cholesterol'] > 200)
        ).astype(int)
        print("✓ Metabolic syndrome")
        
        # Age-adjusted risk
        df_new['Age_BP_risk'] = (df_new['Age'] / 77) * (df_new['BP'] / 200)
        df_new['Age_Chol_risk'] = (df_new['Age'] / 77) * (df_new['Cholesterol'] / 400)
        print("✓ Age-adjusted risk")
        
    except Exception as e:
        print(f"Error in medical features: {e}")
        import traceback
        traceback.print_exc()
    
    return df_new

print("Testing medical features...")
result = create_medical_features(train)
print(f"\nSuccess! Shape: {result.shape}")
print(f"Has NaN? {result.isna().any().any()}")
print(f"Has inf? {np.isinf(result.select_dtypes(include=[np.number])).any().any()}")
