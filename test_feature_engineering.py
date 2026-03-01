import pandas as pd
import numpy as np

train = pd.read_csv('train.csv')

def create_binned_features(df):
    """Create binned versions of continuous features"""
    df_new = df.copy()
    
    try:
        # Bin continuous features into quartiles (use cat.codes to avoid label mismatch)
        df_new['Age_quartile'] = pd.qcut(df_new['Age'], q=4, duplicates='drop').cat.codes
        print("Age_quartile created")
        
        df_new['BP_quartile'] = pd.qcut(df_new['BP'], q=4, duplicates='drop').cat.codes
        print("BP_quartile created")
        
        df_new['Cholesterol_quartile'] = pd.qcut(df_new['Cholesterol'], q=4, duplicates='drop').cat.codes
        print("Cholesterol_quartile created")
        
        df_new['MaxHR_quartile'] = pd.qcut(df_new['Max HR'], q=4, duplicates='drop').cat.codes
        print("MaxHR_quartile created")
        
        # Deciles for more granular binning (use cat.codes to handle variable bin counts)
        df_new['Age_decile'] = pd.qcut(df_new['Age'], q=10, duplicates='drop').cat.codes
        print("Age_decile created")
        
        df_new['BP_decile'] = pd.qcut(df_new['BP'], q=10, duplicates='drop').cat.codes
        print("BP_decile created")
        
    except Exception as e:
        print(f"Error in binned features: {e}")
        import traceback
        traceback.print_exc()
    
    return df_new

print("Testing binned features...")
result = create_binned_features(train)
print(f"Success! Shape: {result.shape}")
print(f"New columns: {[col for col in result.columns if col not in train.columns]}")
