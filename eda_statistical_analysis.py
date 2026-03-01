"""
Heart Disease Dataset - Exploratory Data Analysis (EDA)
Comprehensive statistical analysis, distributions, and data profiling
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import skew, kurtosis, shapiro, normaltest
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("HEART DISEASE DATASET - EXPLORATORY DATA ANALYSIS")
print("="*80)

# ============================================================================
# 1. DATA LOADING
# ============================================================================
print("\n[1] LOADING DATA...")
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

print(f"Training set shape: {train.shape}")
print(f"Test set shape: {test.shape}")
print(f"Total records: {len(train) + len(test)}")

# ============================================================================
# 2. BASIC DATA INFORMATION
# ============================================================================
print("\n" + "="*80)
print("[2] BASIC DATA INFORMATION")
print("="*80)

print("\nColumn Names and Data Types:")
print(train.dtypes)

print("\nDataset Info:")
print(train.info())

print("\nFirst 10 rows:")
print(train.head(10))

print("\nLast 10 rows:")
print(train.tail(10))

# ============================================================================
# 3. MISSING VALUES ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("[3] MISSING VALUES ANALYSIS")
print("="*80)

missing_train = train.isnull().sum()
missing_test = test.isnull().sum()

print("\nMissing values in training set:")
print(missing_train[missing_train > 0] if missing_train.sum() > 0 else "No missing values!")

print("\nMissing values in test set:")
print(missing_test[missing_test > 0] if missing_test.sum() > 0 else "No missing values!")

missing_pct = (train.isnull().sum() / len(train)) * 100
print("\nMissing percentage:")
print(missing_pct[missing_pct > 0] if missing_pct.sum() > 0 else "No missing values!")

# ============================================================================
# 4. DUPLICATE ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("[4] DUPLICATE ANALYSIS")
print("="*80)

dup_train = train.duplicated().sum()
dup_test = test.duplicated().sum()

print(f"Duplicate rows in training set: {dup_train}")
print(f"Duplicate rows in test set: {dup_test}")
print(f"Duplicate rows (%) in training: {(dup_train/len(train))*100:.2f}%")

if dup_train > 0:
    print("\nDuplicate rows in training set:")
    print(train[train.duplicated(keep=False)].head())

# ============================================================================
# 5. TARGET VARIABLE ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("[5] TARGET VARIABLE ANALYSIS")
print("="*80)

print("\nTarget Distribution:")
print(train['Heart Disease'].value_counts())
print("\nTarget Distribution (%):")
print(train['Heart Disease'].value_counts(normalize=True) * 100)

print("\nTarget Classes:")
print(f"Unique values: {train['Heart Disease'].nunique()}")
print(f"Classes: {sorted(train['Heart Disease'].unique())}")

# Visualize target distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Count plot
train['Heart Disease'].value_counts().plot(kind='bar', ax=axes[0], color=['steelblue', 'coral'])
axes[0].set_title('Target Variable Distribution (Count)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Heart Disease')
axes[0].set_ylabel('Count')
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)

# Pie chart
train['Heart Disease'].value_counts().plot(kind='pie', ax=axes[1], autopct='%1.1f%%', colors=['steelblue', 'coral'])
axes[1].set_title('Target Variable Distribution (%)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('')

plt.tight_layout()
plt.savefig('01_target_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 6. NUMERICAL COLUMNS STATISTICS
# ============================================================================
print("\n" + "="*80)
print("[6] NUMERICAL COLUMNS STATISTICS")
print("="*80)

numeric_cols = train.select_dtypes(include=[np.number]).columns.tolist()
if 'id' in numeric_cols:
    numeric_cols.remove('id')

print(f"\nNumeric columns: {numeric_cols}")
print(f"Total numeric features: {len(numeric_cols)}")

# Detailed statistics
print("\n" + "-"*80)
print("DESCRIPTIVE STATISTICS")
print("-"*80)
stats_df = train[numeric_cols].describe().T
stats_df['range'] = stats_df['max'] - stats_df['min']
stats_df['iqr'] = stats_df['75%'] - stats_df['25%']
stats_df['skewness'] = train[numeric_cols].skew()
stats_df['kurtosis'] = train[numeric_cols].kurtosis()
stats_df['cv'] = (stats_df['std'] / stats_df['mean']) * 100  # Coefficient of variation

print(stats_df.round(4))

# Save statistics to CSV
stats_df.to_csv('statistical_summary.csv')
print("\n✓ Statistical summary saved to 'statistical_summary.csv'")

# ============================================================================
# 7. DETAILED FEATURE STATISTICS
# ============================================================================
print("\n" + "="*80)
print("[7] DETAILED FEATURE STATISTICS")
print("="*80)

for col in numeric_cols:
    data = train[col]
    print(f"\n{col}:")
    print(f"  Count: {data.count()}")
    print(f"  Mean: {data.mean():.4f}")
    print(f"  Median: {data.median():.4f}")
    print(f"  Mode: {data.mode().values[0] if len(data.mode()) > 0 else 'N/A'}")
    print(f"  Std Dev: {data.std():.4f}")
    print(f"  Variance: {data.var():.4f}")
    print(f"  Coefficient of Variation: {(data.std()/data.mean())*100:.2f}%")
    print(f"  Min: {data.min():.4f}")
    print(f"  Q1 (25%): {data.quantile(0.25):.4f}")
    print(f"  Q2 (50%): {data.quantile(0.50):.4f}")
    print(f"  Q3 (75%): {data.quantile(0.75):.4f}")
    print(f"  Max: {data.max():.4f}")
    print(f"  Range: {data.max() - data.min():.4f}")
    print(f"  IQR: {data.quantile(0.75) - data.quantile(0.25):.4f}")
    print(f"  Skewness: {skew(data):.4f}")
    print(f"  Kurtosis: {kurtosis(data):.4f}")
    print(f"  Zero count: {(data == 0).sum()}")
    print(f"  Negative count: {(data < 0).sum()}")
    print(f"  Outliers (IQR method, 1.5*IQR): {((data < (data.quantile(0.25) - 1.5*(data.quantile(0.75) - data.quantile(0.25)))) | (data > (data.quantile(0.75) + 1.5*(data.quantile(0.75) - data.quantile(0.25))))).sum()}")

# ============================================================================
# 8. DISTRIBUTION ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("[8] DISTRIBUTION ANALYSIS")
print("="*80)

fig, axes = plt.subplots(5, 3, figsize=(16, 14))
axes = axes.flatten()

for idx, col in enumerate(numeric_cols):
    # Histogram with KDE
    axes[idx].hist(train[col], bins=30, alpha=0.7, edgecolor='black', color='steelblue')
    axes[idx].set_title(f'{col} Distribution', fontsize=10, fontweight='bold')
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel('Frequency')
    axes[idx].grid(alpha=0.3)
    
    # Add statistics text
    mean_val = train[col].mean()
    median_val = train[col].median()
    axes[idx].axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
    axes[idx].axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}')
    axes[idx].legend(fontsize=8)

# Remove extra subplots
for idx in range(len(numeric_cols), len(axes)):
    fig.delaxes(axes[idx])

plt.tight_layout()
plt.savefig('02_distributions_histograms.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 9. BOX PLOTS AND OUTLIERS
# ============================================================================
print("\n" + "="*80)
print("[9] BOX PLOTS AND OUTLIER ANALYSIS")
print("="*80)

fig, axes = plt.subplots(5, 3, figsize=(16, 14))
axes = axes.flatten()

outlier_counts = {}

for idx, col in enumerate(numeric_cols):
    # Box plot
    bp = axes[idx].boxplot(train[col], vert=True, patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    axes[idx].set_title(f'{col} Box Plot', fontsize=10, fontweight='bold')
    axes[idx].set_ylabel(col)
    axes[idx].grid(alpha=0.3, axis='y')
    
    # Calculate outliers using IQR method
    Q1 = train[col].quantile(0.25)
    Q3 = train[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outlier_mask = (train[col] < lower_bound) | (train[col] > upper_bound)
    outlier_count = outlier_mask.sum()
    outlier_counts[col] = {
        'count': outlier_count,
        'percentage': (outlier_count / len(train)) * 100,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound
    }

# Remove extra subplots
for idx in range(len(numeric_cols), len(axes)):
    fig.delaxes(axes[idx])

plt.tight_layout()
plt.savefig('03_box_plots.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nOutlier Analysis (IQR method: 1.5 × IQR):")
print("-"*80)
for col, info in outlier_counts.items():
    print(f"{col}:")
    print(f"  Outliers: {info['count']} ({info['percentage']:.2f}%)")
    print(f"  Lower bound: {info['lower_bound']:.4f}")
    print(f"  Upper bound: {info['upper_bound']:.4f}")

# ============================================================================
# 10. NORMALITY TESTS
# ============================================================================
print("\n" + "="*80)
print("[10] NORMALITY TESTS")
print("="*80)

print("\nShapiro-Wilk Test (p-value > 0.05 indicates normality):")
print("-"*80)

normality_results = {}
for col in numeric_cols:
    # Use sample if data too large (Shapiro-Wilk has limitations with large samples)
    sample = train[col].sample(n=min(5000, len(train)), random_state=42)
    statistic, p_value = shapiro(sample)
    is_normal = "Normal" if p_value > 0.05 else "Not Normal"
    normality_results[col] = {'statistic': statistic, 'p_value': p_value, 'normal': is_normal}
    print(f"{col}: p-value = {p_value:.6f} ({is_normal})")

# ============================================================================
# 11. CORRELATION ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("[11] CORRELATION ANALYSIS")
print("="*80)

correlation_matrix = train[numeric_cols].corr()

print("\nCorrelation with Target Variable:")
print("-"*80)
target_corr = train[numeric_cols].corrwith(train['Heart Disease']).sort_values(ascending=False)
print(target_corr)

# Visualize correlation matrix
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, ax=ax, cbar_kws={'label': 'Correlation'},
            linewidths=0.5, linecolor='gray')
ax.set_title('Correlation Matrix - Numeric Features', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('04_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# Target correlation
fig, ax = plt.subplots(figsize=(10, 8))
target_corr.sort_values().plot(kind='barh', ax=ax, color=['red' if x < 0 else 'green' for x in target_corr.sort_values().values])
ax.set_title('Feature Correlation with Target Variable', fontsize=12, fontweight='bold')
ax.set_xlabel('Correlation Coefficient')
ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
ax.grid(alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('05_target_correlation.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 12. CATEGORICAL VARIABLES ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("[12] CATEGORICAL VARIABLES ANALYSIS")
print("="*80)

categorical_cols = train.select_dtypes(include=['object']).columns.tolist()
if 'id' in categorical_cols:
    categorical_cols.remove('id')

print(f"\nCategorical columns: {categorical_cols if categorical_cols else 'None'}")

# Analyze each categorical variable
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

for idx, col in enumerate(numeric_cols[:6]):  # Show distributions for first 6 numeric
    data = train[col]
    axes[idx].hist(data, bins=30, alpha=0.7, edgecolor='black', color='steelblue')
    axes[idx].set_title(f'{col}', fontsize=10, fontweight='bold')
    axes[idx].set_ylabel('Frequency')
    axes[idx].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('06_feature_distributions.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 13. SKEWNESS AND KURTOSIS
# ============================================================================
print("\n" + "="*80)
print("[13] SKEWNESS AND KURTOSIS ANALYSIS")
print("="*80)

print("\nSkewness (measures asymmetry; >1 or <-1 indicates high skew):")
print("-"*80)
for col in numeric_cols:
    skewness = skew(train[col])
    print(f"{col}: {skewness:.4f}")

print("\nKurtosis (measures tail behavior; >3 indicates heavy tails):")
print("-"*80)
for col in numeric_cols:
    kurt = kurtosis(train[col])
    print(f"{col}: {kurt:.4f}")

# Visualize skewness
fig, ax = plt.subplots(figsize=(12, 6))
skewness_vals = [skew(train[col]) for col in numeric_cols]
colors = ['red' if abs(x) > 1 else 'yellow' if abs(x) > 0.5 else 'green' for x in skewness_vals]
ax.barh(numeric_cols, skewness_vals, color=colors, alpha=0.7)
ax.set_xlabel('Skewness Value', fontsize=12)
ax.set_title('Feature Skewness Distribution', fontsize=12, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
ax.axvline(x=1, color='red', linestyle='--', linewidth=1, alpha=0.5, label='High Skew Threshold')
ax.axvline(x=-1, color='red', linestyle='--', linewidth=1, alpha=0.5)
ax.legend()
ax.grid(alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('07_skewness_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 14. SUMMARY STATISTICS TABLE
# ============================================================================
print("\n" + "="*80)
print("[14] COMPREHENSIVE SUMMARY TABLE")
print("="*80)

summary_table = pd.DataFrame({
    'Feature': numeric_cols,
    'Count': [train[col].count() for col in numeric_cols],
    'Mean': [train[col].mean() for col in numeric_cols],
    'Median': [train[col].median() for col in numeric_cols],
    'Std Dev': [train[col].std() for col in numeric_cols],
    'Min': [train[col].min() for col in numeric_cols],
    'Max': [train[col].max() for col in numeric_cols],
    'Q1': [train[col].quantile(0.25) for col in numeric_cols],
    'Q3': [train[col].quantile(0.75) for col in numeric_cols],
    'IQR': [train[col].quantile(0.75) - train[col].quantile(0.25) for col in numeric_cols],
    'Skewness': [skew(train[col]) for col in numeric_cols],
    'Kurtosis': [kurtosis(train[col]) for col in numeric_cols],
    'Outliers': [outlier_counts[col]['count'] for col in numeric_cols],
    'Outlier %': [outlier_counts[col]['percentage'] for col in numeric_cols],
})

print(summary_table.to_string(index=False))

# Save to CSV
summary_table.to_csv('comprehensive_summary_statistics.csv', index=False)
print("\n✓ Comprehensive summary saved to 'comprehensive_summary_statistics.csv'")

# ============================================================================
# 15. DATA QUALITY REPORT
# ============================================================================
print("\n" + "="*80)
print("[15] DATA QUALITY REPORT")
print("="*80)

print(f"\nTotal Records: {len(train)}")
print(f"Total Features: {len(train.columns)}")
print(f"Numeric Features: {len(numeric_cols)}")
print(f"Categorical Features: {len(categorical_cols)}")
print(f"Total Missing Values: {train.isnull().sum().sum()}")
print(f"Total Duplicate Rows: {train.duplicated().sum()}")
print(f"Memory Usage: {train.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# Data completeness
completeness = (1 - (train.isnull().sum().sum() / (len(train) * len(train.columns)))) * 100
print(f"Data Completeness: {completeness:.2f}%")

# ============================================================================
# 16. FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)

print(f"\nFiles generated:")
print("  1. 01_target_distribution.png")
print("  2. 02_distributions_histograms.png")
print("  3. 03_box_plots.png")
print("  4. 04_correlation_matrix.png")
print("  5. 05_target_correlation.png")
print("  6. 06_feature_distributions.png")
print("  7. 07_skewness_distribution.png")
print("  8. statistical_summary.csv")
print("  9. comprehensive_summary_statistics.csv")

print("\n" + "="*80)
