import pandas as pd
import numpy as np

train = pd.read_csv('train.csv')

print('Unique values per feature:')
for col in train.columns:
    print(f'{col}: {train[col].nunique()} unique values')

print('\n' + '='*60)
print('Value ranges:')
print(train.describe())

print('\n' + '='*60)
print('Sample values for categorical features:')
for col in ['Sex', 'Chest pain type', 'FBS over 120', 'EKG results', 'Exercise angina', 'Slope of ST', 'Number of vessels fluro', 'Thallium']:
    print(f'\n{col}: {sorted(train[col].unique())}')
