# 📉 Customer Churn Analysis & Prediction

An end-to-end data science project analyzing telecom customer churn using **SQL**, **Python**, and **Machine Learning**. The project covers data exploration, business intelligence queries, feature engineering, and predictive modeling.

---

## 🔍 Project Overview

| Detail | Info |
|---|---|
| **Dataset** | IBM Telco Customer Churn (7,043 records) |
| **Churn Rate** | 24.3% |
| **Best Model** | Random Forest (AUC = 0.73) |
| **Monthly Revenue at Risk** | $96,500 (month-to-month churners) |

---

## 📁 Project Structure

```
customer-churn-analysis/
├── 01_eda.py              # Exploratory Data Analysis (6 charts)
├── 02_sql_analysis.py     # SQL queries via SQLite3 (CTEs, Window Functions)
├── 03_modeling.py         # Feature Engineering + ML Modeling
├── telco_churn.csv        # Dataset
├── outputs/               # Generated charts and visualizations
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-analysis.git
cd customer-churn-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the pipeline
```bash
# Step 1: EDA
python 01_eda.py

# Step 2: SQL Analysis
python 02_sql_analysis.py

# Step 3: ML Modeling
python 03_modeling.py
```

All charts are saved to the `outputs/` folder automatically.

---

## 📊 Key Findings

### 1. Contract Type is the #1 Churn Driver
| Contract | Churn Rate |
|---|---|
| Month-to-month | **36.9%** |
| One year | 12.8% |
| Two year | 6.5% |

### 2. Early Tenure = Highest Risk
Customers in their **first 6 months** churn at **34.2%** — nearly double the rate of long-tenure customers.

### 3. Fiber Optic Dissatisfaction
Fiber optic subscribers churn at **30.0%** despite paying higher monthly charges, signaling service-quality issues.

---

## 🤖 ML Models

| Model | Test AUC | CV AUC (5-fold) |
|---|---|---|
| Logistic Regression | 0.727 | 0.736 ± 0.010 |
| Random Forest | **0.727** | **0.736 ± 0.013** |

**Top 3 Features (Random Forest):**
1. Contract type
2. Total Charges
3. Charge Per Month (engineered)

### Risk Segmentation
| Risk Tier | Customers | Actual Churners | Precision |
|---|---|---|---|
| Low Risk (<30%) | 514 | 40 | 7.8% |
| Medium Risk (30–60%) | 653 | 196 | 30.0% |
| High Risk (>60%) | 242 | 107 | **44.2%** |

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **Data Processing:** Pandas, NumPy
- **SQL:** SQLite3 (CTEs, Window Functions)
- **Visualization:** Matplotlib, Seaborn
- **ML:** Scikit-learn (Logistic Regression, Random Forest)
- **Version Control:** Git / GitHub

---

## 📈 Sample Visualizations

> Charts are auto-generated in `outputs/` when scripts are run.

- `01_churn_distribution.png` — Overall churn split
- `02_numerical_distributions.png` — Tenure, charges by churn status
- `03_categorical_churn_rates.png` — Churn rate by contract, internet, payment method
- `04_tenure_churn.png` — Churn rate across tenure segments
- `07_model_evaluation.png` — ROC curves + Confusion matrix
- `08_feature_importance.png` — Random Forest feature importance

---

## 👤 Author

**Aditya Raj Singh**  
Aspiring Data Analyst | B.Tech CSE, Bennett University  
📧 rajsinghaditya20@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/aditya-raj-singh078)

---

## 📄 License

This project is open source under the [MIT License](LICENSE).
