import joblib
import pandas as pd
from sklearn.metrics import accuracy_score

# Load data
train_df = pd.read_csv('train.csv')
X_train = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train = (train_df['Heart Disease'] == 'Presence').astype(int)

# Engineer features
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

X_train_eng = engineer_features(X_train).fillna(X_train.median())

# Load model
model = joblib.load('improved_model.joblib')
scaler = joblib.load('improved_scaler.joblib')

X_train_scaled = scaler.transform(X_train_eng)
train_pred = model.predict(X_train_scaled)
acc = accuracy_score(y_train, train_pred)

print('='*60)
print('CURRENT MODEL ACCURACY')
print('='*60)
print(f'Accuracy: {acc*100:.2f}%')
print(f'Model: Stacking Ensemble (CatBoost+XGBoost+LightGBM+RF)')
print('='*60)
