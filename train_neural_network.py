import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib
import gc

print("="*80)
print("NEURAL NETWORK FOR AUC-ROC OPTIMIZATION")
print("="*80)

# Load data
print("\n[1/6] Loading data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train_full = train_df.drop(['id', 'Heart Disease'], axis=1)
y_train_full = (train_df['Heart Disease'] == 'Presence').astype(int).values
X_test = test_df.drop('id', axis=1)
test_ids = test_df['id'].values

print(f"Full Train: {X_train_full.shape}")

# Stratified sampling
X_train, _, y_train, _ = train_test_split(
    X_train_full, y_train_full, test_size=0.5, random_state=42, stratify=y_train_full
)
print(f"Sample Train: {X_train.shape}")

# Feature engineering (ultra-advanced)
print("\n[2/6] Engineering features...")

def ultra_advanced_features(df):
    df_new = df.copy()
    
    # Interactions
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
    
    # Polynomials
    df_new['age2'] = df['Age'] ** 2
    df_new['age3'] = df['Age'] ** 3
    df_new['chol2'] = df['Cholesterol'] ** 2
    df_new['chol3'] = df['Cholesterol'] ** 3
    df_new['bp2'] = df['BP'] ** 2
    df_new['st2'] = df['ST depression'] ** 2
    df_new['st3'] = df['ST depression'] ** 3
    df_new['hr2'] = df['Max HR'] ** 2
    
    # Log transforms
    df_new['log_age'] = np.log(df['Age'] + 1)
    df_new['log_chol'] = np.log(df['Cholesterol'] + 1)
    df_new['log_bp'] = np.log(df['BP'] + 1)
    
    # Ratios
    df_new['chol_age'] = df['Cholesterol'] / (df['Age'] + 1)
    df_new['bp_age'] = df['BP'] / (df['Age'] + 1)
    df_new['hr_age'] = df['Max HR'] / (df['Age'] + 1)
    df_new['st_age'] = df['ST depression'] / (df['Age'] + 1)
    df_new['hr_bp'] = df['Max HR'] / (df['BP'] + 1)
    
    # 3-way interactions
    df_new['age_chol_bp'] = (df['Age'] * df['Cholesterol'] * df['BP']) / 100000
    df_new['age_bp_st'] = (df['Age'] * df['BP'] * df['ST depression']) / 1000
    df_new['chol_bp_hr'] = (df['Cholesterol'] * df['BP'] * df['Max HR']) / 1000000
    
    # Risk scores
    df_new['risk_1'] = (df['Age'] * 0.40 + df['Cholesterol'] * 0.20 + 
                        df['BP'] * 0.20 + df['ST depression'] * 0.20)
    df_new['risk_2'] = (df['ST depression'] * 0.40 + df['Age'] * 0.30 + 
                        df['BP'] * 0.20 + df['Cholesterol'] * 0.10)
    df_new['risk_3'] = (df['Cholesterol'] * 0.30 + df['BP'] * 0.30 + 
                        df['ST depression'] * 0.25 + (220 - df['Age']) * 0.15)
    df_new['risk_4'] = (df['Age'] * 0.25 + df['Max HR'] * 0.25 + 
                        df['Cholesterol'] * 0.25 + df['ST depression'] * 0.25)
    
    # Heart rate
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
    
    # Binary flags
    df_new['high_chol'] = (df['Cholesterol'] > 240).astype(int)
    df_new['high_bp'] = (df['BP'] > 140).astype(int)
    df_new['abnormal_st'] = (df['ST depression'] > 1).astype(int)
    df_new['severe_st'] = (df['ST depression'] > 2).astype(int)
    df_new['has_angina'] = df['Exercise angina']
    df_new['risk_combo'] = df_new['high_chol'] + df_new['high_bp'] + df_new['has_angina']
    
    return df_new

X_train_eng = ultra_advanced_features(X_train)
X_test_eng = ultra_advanced_features(X_test)
X_train_full_eng = ultra_advanced_features(X_train_full)

X_train_eng = X_train_eng.fillna(X_train_eng.median())
X_test_eng = X_test_eng.fillna(X_train_eng.median())
X_train_full_eng = X_train_full_eng.fillna(X_train_eng.median())

print(f"Features: {X_train_eng.shape[1]}")

# Scaling
print("\n[3/6] Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_eng)
X_test_scaled = scaler.transform(X_test_eng)
X_train_full_scaled = scaler.transform(X_train_full_eng)

del X_train, X_train_full, X_train_eng, X_train_full_eng, X_test, X_test_eng
gc.collect()

# Neural Network Architecture
print("\n[4/6] Building neural network...")

input_dim = X_train_scaled.shape[1]

model = keras.Sequential([
    layers.Input(shape=(input_dim,)),
    
    # First block
    layers.Dense(256, kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dropout(0.3),
    
    # Second block
    layers.Dense(128, kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dropout(0.3),
    
    # Third block
    layers.Dense(64, kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dropout(0.25),
    
    # Fourth block
    layers.Dense(32, kernel_regularizer=regularizers.l2(0.0005)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dropout(0.2),
    
    # Fifth block
    layers.Dense(16, kernel_regularizer=regularizers.l2(0.0005)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dropout(0.15),
    
    # Output
    layers.Dense(1, activation='sigmoid')
])

# Compile
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['binary_accuracy', keras.metrics.AUC(name='auc')]
)

print(model.summary())

# Callbacks
early_stop = EarlyStopping(
    monitor='auc',
    patience=15,
    restore_best_weights=True,
    mode='max'
)

reduce_lr = ReduceLROnPlateau(
    monitor='auc',
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    mode='max'
)

# Train
print("\n[5/6] Training neural network...")

# Calculate class weight for imbalanced data
class_weight = {
    0: len(y_train[y_train==1]) / len(y_train[y_train==0]),
    1: 1.0
}

history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=256,
    validation_split=0.2,
    class_weight=class_weight,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

print(f"✓ Training completed")

# Evaluate on full training set
print("\n[6/6] Evaluating and generating predictions...")

train_pred_proba = model.predict(X_train_full_scaled, batch_size=512, verbose=0)[:, 0]
train_auc = roc_auc_score(y_train_full, train_pred_proba)
train_acc = accuracy_score(y_train_full, (train_pred_proba >= 0.5).astype(int))

print(f"\n{'='*80}")
print(f"NEURAL NETWORK PERFORMANCE")
print(f"{'='*80}")
print(f"Training AUC-ROC: {train_auc:.6f}")
print(f"Training Accuracy: {train_acc:.6f} ({train_acc*100:.2f}%)")

# Test predictions
print("\nGenerating test predictions...")
test_pred_proba = model.predict(X_test_scaled, batch_size=512, verbose=0)[:, 0]

# Create submission
submission = pd.DataFrame({
    'id': test_ids,
    'Heart Disease': test_pred_proba
})

submission.to_csv("submission_neural_network.csv", index=False)
print(f"✓ Saved: submission_neural_network.csv")

print(f"\nPrediction Statistics:")
print(submission['Heart Disease'].describe())

# Save model
model.save('neural_network_model.h5')
joblib.dump(scaler, 'neural_network_scaler.joblib')
print(f"✓ Saved model: neural_network_model.h5")
print(f"✓ Saved scaler: neural_network_scaler.joblib")

print(f"\n{'='*80}")
print(f"NEURAL NETWORK SUMMARY")
print(f"{'='*80}")
print(f"Architecture: 5 hidden layers (256→128→64→32→16)")
print(f"Activation: ReLU + BatchNorm + Dropout")
print(f"Output: Sigmoid (binary classification)")
print(f"Loss: Binary Crossentropy")
print(f"Optimizer: Adam (initial lr=0.001)")
print(f"AUC-ROC: {train_auc:.6f}")
print(f"{'='*80}\n")
