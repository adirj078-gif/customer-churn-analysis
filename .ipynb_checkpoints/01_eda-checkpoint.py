"""
Customer Churn Analysis — Step 1: Exploratory Data Analysis
Dataset: Telco Customer Churn (IBM / Kaggle)
Author: Aditya Raj Singh
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
DATA_PATH    = "telco_churn.csv"
OUTPUT_DIR   = "outputs/"
PALETTE      = {"Yes": "#E74C3C", "No": "#2ECC71"}
PLOT_STYLE   = "seaborn-v0_8-whitegrid"

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)
plt.style.use(PLOT_STYLE)


# ─────────────────────────────────────────────
# 1. LOAD & INITIAL INSPECTION
# ─────────────────────────────────────────────
print("=" * 55)
print("  CUSTOMER CHURN — EXPLORATORY DATA ANALYSIS")
print("=" * 55)

df = pd.read_csv(DATA_PATH)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

print(f"\n[INFO] Shape          : {df.shape}")
print(f"[INFO] Missing values : {df.isnull().sum().sum()}")
print(f"[INFO] Duplicate rows : {df.duplicated().sum()}")
print(f"\n[INFO] Dtypes:\n{df.dtypes.to_string()}")

# Fill missing TotalCharges with MonthlyCharges (new customers, tenure=0)
df['TotalCharges'].fillna(df['MonthlyCharges'], inplace=True)

print("\n--- Descriptive Statistics (Numeric) ---")
print(df[['tenure', 'MonthlyCharges', 'TotalCharges']].describe().round(2).to_string())


# ─────────────────────────────────────────────
# 2. CHURN DISTRIBUTION
# ─────────────────────────────────────────────
churn_counts = df['Churn'].value_counts()
churn_pct    = df['Churn'].value_counts(normalize=True) * 100

print("\n--- Churn Distribution ---")
for label in ['Yes', 'No']:
    print(f"  Churn={label}: {churn_counts[label]:,}  ({churn_pct[label]:.1f}%)")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Churn Distribution Overview", fontsize=15, fontweight='bold')

# Bar chart
bars = axes[0].bar(churn_counts.index, churn_counts.values,
                   color=[PALETTE[k] for k in churn_counts.index],
                   edgecolor='white', linewidth=1.5, width=0.5)
axes[0].set_title("Count by Churn Status")
axes[0].set_xlabel("Churn"); axes[0].set_ylabel("Number of Customers")
for bar, val in zip(bars, churn_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                 f"{val:,}", ha='center', fontweight='bold')

# Pie chart
axes[1].pie(churn_counts.values, labels=churn_counts.index,
            colors=[PALETTE[k] for k in churn_counts.index],
            autopct='%1.1f%%', startangle=90,
            textprops={'fontsize': 12})
axes[1].set_title("Churn Share")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}01_churn_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print("[SAVED] 01_churn_distribution.png")


# ─────────────────────────────────────────────
# 3. NUMERICAL FEATURE DISTRIBUTIONS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Numerical Features by Churn Status", fontsize=14, fontweight='bold')
num_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
titles       = ['Tenure (Months)', 'Monthly Charges ($)', 'Total Charges ($)']

for ax, feat, title in zip(axes, num_features, titles):
    for churn_val, color in PALETTE.items():
        subset = df[df['Churn'] == churn_val][feat]
        ax.hist(subset, bins=30, alpha=0.65, color=color,
                label=f"Churn={churn_val}", edgecolor='white')
    ax.set_title(title); ax.set_xlabel(feat); ax.set_ylabel("Count")
    ax.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}02_numerical_distributions.png", dpi=150, bbox_inches='tight')
plt.close()
print("[SAVED] 02_numerical_distributions.png")

# Print key statistics
for feat in num_features:
    group = df.groupby('Churn')[feat].mean().round(2)
    print(f"\n  Avg {feat}: Churned={group['Yes']}, Retained={group['No']}")


# ─────────────────────────────────────────────
# 4. CATEGORICAL FEATURES vs CHURN
# ─────────────────────────────────────────────
cat_features = ['Contract', 'InternetService', 'PaymentMethod',
                'PaperlessBilling', 'gender', 'SeniorCitizen']

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Churn Rate by Categorical Features", fontsize=15, fontweight='bold')
axes = axes.flatten()

for ax, feat in zip(axes, cat_features):
    churn_rate = (df.groupby(feat)['Churn']
                    .apply(lambda x: (x == 'Yes').sum() / len(x) * 100)
                    .reset_index(name='ChurnRate')
                    .sort_values('ChurnRate', ascending=False))
    bars = ax.barh(churn_rate[feat], churn_rate['ChurnRate'],
                   color=['#E74C3C' if v > 25 else '#F39C12' if v > 15 else '#2ECC71'
                          for v in churn_rate['ChurnRate']],
                   edgecolor='white')
    for bar, val in zip(bars, churn_rate['ChurnRate']):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va='center', fontsize=9)
    ax.set_title(feat, fontweight='bold')
    ax.set_xlabel("Churn Rate (%)")
    ax.axvline(x=25, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}03_categorical_churn_rates.png", dpi=150, bbox_inches='tight')
plt.close()
print("[SAVED] 03_categorical_churn_rates.png")


# ─────────────────────────────────────────────
# 5. TENURE SEGMENTATION ANALYSIS
# ─────────────────────────────────────────────
df['TenureBucket'] = pd.cut(df['tenure'],
    bins=[0, 6, 12, 24, 48, 72],
    labels=['0-6 mo', '7-12 mo', '13-24 mo', '25-48 mo', '49-72 mo'])

tenure_analysis = df.groupby('TenureBucket').agg(
    Customers=('customerID', 'count'),
    ChurnCount=('Churn', lambda x: (x == 'Yes').sum()),
    AvgMonthly=('MonthlyCharges', 'mean')
).reset_index()
tenure_analysis['ChurnRate'] = (tenure_analysis['ChurnCount'] /
                                 tenure_analysis['Customers'] * 100).round(1)

print("\n--- Churn Rate by Tenure Bucket ---")
print(tenure_analysis.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
colors = ['#E74C3C' if r > 30 else '#F39C12' if r > 20 else '#2ECC71'
          for r in tenure_analysis['ChurnRate']]
bars = ax.bar(tenure_analysis['TenureBucket'].astype(str),
              tenure_analysis['ChurnRate'], color=colors, edgecolor='white', width=0.6)
for bar, val in zip(bars, tenure_analysis['ChurnRate']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{val}%", ha='center', fontweight='bold', fontsize=11)
ax.set_title("Churn Rate by Tenure Segment", fontsize=13, fontweight='bold')
ax.set_xlabel("Tenure Bucket"); ax.set_ylabel("Churn Rate (%)")
ax.set_ylim(0, max(tenure_analysis['ChurnRate']) + 10)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}04_tenure_churn.png", dpi=150, bbox_inches='tight')
plt.close()
print("[SAVED] 04_tenure_churn.png")


# ─────────────────────────────────────────────
# 6. CORRELATION HEATMAP
# ─────────────────────────────────────────────
df_encoded = df.copy()
df_encoded['Churn_bin'] = (df['Churn'] == 'Yes').astype(int)
cat_cols = df_encoded.select_dtypes(include='object').columns.tolist()
cat_cols.remove('customerID'); cat_cols.remove('Churn')
for col in cat_cols:
    df_encoded[col] = pd.Categorical(df_encoded[col]).codes

num_cols_corr = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen', 'Churn_bin']
corr_matrix   = df_encoded[num_cols_corr].corr()

fig, ax = plt.subplots(figsize=(8, 6))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdYlGn",
            linewidths=0.5, ax=ax, vmin=-1, vmax=1)
ax.set_title("Correlation Matrix (Key Features + Churn)", fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}05_correlation_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print("[SAVED] 05_correlation_heatmap.png")


# ─────────────────────────────────────────────
# 7. MONTHLY CHARGES BOXPLOT
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
data_plot = [df[df['Contract'] == c]['MonthlyCharges'] for c in df['Contract'].unique()]
bp = ax.boxplot(data_plot, patch_artist=True, notch=True,
                labels=df['Contract'].unique())
colors_box = ['#E74C3C', '#F39C12', '#2ECC71']
for patch, color in zip(bp['boxes'], colors_box):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_title("Monthly Charges Distribution by Contract Type", fontsize=13, fontweight='bold')
ax.set_xlabel("Contract Type"); ax.set_ylabel("Monthly Charges ($)")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}06_charges_boxplot.png", dpi=150, bbox_inches='tight')
plt.close()
print("[SAVED] 06_charges_boxplot.png")

print("\n[DONE] EDA complete. All plots saved to outputs/")
