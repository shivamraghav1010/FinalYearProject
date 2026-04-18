import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import nbformat as nbf
import os

# 1. Generate Fake Data
np.random.seed(42)
random.seed(42)

n_patients = 1200
patient_ids = [f'PT{i:04d}' for i in range(1, n_patients + 1)]
ages = np.random.normal(loc=65, scale=18, size=n_patients)
ages = np.clip(ages, 18, 99).astype(int)

genders = np.random.choice(['Male', 'Female'], p=[0.55, 0.45], size=n_patients)
diagnoses = np.random.choice(['Sepsis', 'Pneumonia', 'Heart Failure', 'Stroke', 'Post-Op', 'Trauma'], 
                             p=[0.2, 0.25, 0.15, 0.15, 0.15, 0.1], size=n_patients)

# ICU Admission (yes/no based on some logic)
icu_probs = [0.9 if d in ['Sepsis', 'Trauma'] else 0.4 for d in diagnoses]
icu_probs = [min(0.98, p + (a-50)*0.005) for p, a in zip(icu_probs, ages)]
icu_admission = [np.random.rand() < p for p in icu_probs]

# Length of stay
los_icu = []
for i, icu in enumerate(icu_admission):
    if not icu:
        los_icu.append(0)
    else:
        base = 3
        if diagnoses[i] == 'Sepsis': base += 4
        if diagnoses[i] == 'Pneumonia': base += 3
        if ages[i] > 70: base += 2
        stay = int(np.random.gamma(base, 1.0))
        los_icu.append(max(1, stay))

admission_dates = [datetime(2023, 1, 1) + timedelta(days=random.randint(0, 360)) for _ in range(n_patients)]
discharge_dates = [ad + timedelta(days=max(1, stay + random.randint(1, 5))) for ad, stay in zip(admission_dates, los_icu)]

# Convert dates to string
admission_dates_str = [d.strftime('%Y-%m-%d') for d in admission_dates]
discharge_dates_str = [d.strftime('%Y-%m-%d') for d in discharge_dates]

# Add missingness computationally
ages_with_nans = [float(a) for a in ages]
for i in range(10): discharge_dates_str[random.randint(0, n_patients-1)] = np.nan
for i in range(5): ages_with_nans[random.randint(0, n_patients-1)] = np.nan

# Ventilator use
vent_probs = [0.8 if d == 'Pneumonia' else 0.5 if d == 'Sepsis' else 0.1 for d in diagnoses]
vent_probs = [p * 1.5 if a > 75 else p for p, a in zip(vent_probs, ages_with_nans)]
vent_probs = [min(0.95, p) if not np.isnan(p) else 0.1 for p in vent_probs]
vent_used = [np.random.rand() < p if icu else False for p, icu in zip(vent_probs, icu_admission)]

# Outcome
death_prob = []
for i in range(n_patients):
    prob = 0.05
    if vent_used[i]: prob += 0.2
    if ages_with_nans[i] > 80: prob += 0.15
    if diagnoses[i] in ['Sepsis', 'Stroke']: prob += 0.1
    death_prob.append(min(0.9, prob))
outcome = ['Deceased' if np.random.rand() < p else 'Recovered' for p in death_prob]

# Replace some with dirty data
icu_admission_str = ['Yes' if x else 'No' for x in icu_admission]
icu_admission_str[10] = 'Y'
icu_admission_str[55] = 'N'

df = pd.DataFrame({
    'patient_id': patient_ids,
    'age': ages_with_nans,
    'gender': genders,
    'diagnosis': diagnoses,
    'admission_date': admission_dates_str,
    'discharge_date': discharge_dates_str,
    'icu_admission': icu_admission_str,
    'ventilator_used': ['Yes' if x else 'No' for x in vent_used],
    'outcome': outcome
})

df.to_csv('icu_dataset.csv', index=False)

# 2. Generate Data Dictionary
data_dict = """# Data Dictionary: ICU Utilization Dataset

| Column Name       | Data Type | Description |
|-------------------|-----------|-------------|
| patient_id        | String    | Unique identifier for each patient. |
| age               | Numeric   | Age of the patient in years (synthetic missing values included). |
| gender            | String    | Gender of the patient (Male/Female). |
| diagnosis         | String    | Primary admission diagnosis (e.g., Sepsis, Pneumonia, Trauma, etc.). |
| admission_date    | Date      | Date the patient was admitted to the hospital. |
| discharge_date    | Date      | Date the patient was discharged or died (synthetic missing values included). |
| icu_admission     | String    | Indicates whether the patient was admitted to the ICU (Yes/No, with some dirty data). |
| ventilator_used   | String    | Indicates whether mechanical ventilation was used natively during stay (Yes/No). |
| outcome           | String    | Final outcome of the patient's stay (Recovered/Deceased). |
"""
with open('data_dictionary.md', 'w') as f:
    f.write(data_dict)

# 3. Create Jupyter Notebook using nbformat
nb = nbf.v4.new_notebook()

cells = []

cells.append(nbf.v4.new_markdown_cell("""# 🏥 ICU Utilization Pattern Analysis
## Project Overview
This project focuses on analyzing ICU usage patterns using a synthetic healthcare dataset. The analysis aims to extract insights regarding patient demographics, resource utilization (e.g., beds, ventilators), patient outcomes, and to identify high-risk groups.

### Objectives:
* Analyze ICU utilization trends over time.
* Identify high-risk patient demographic groups.
* Study ICU stay duration based on diagnosis.
* Evaluate resource usage such as ventilators.
* Assess Key Performance Indicators (KPIs)."""))

cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual aesthetics
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.figsize'] = (10, 6)

import warnings
warnings.filterwarnings('ignore')"""))

cells.append(nbf.v4.new_markdown_cell("""## 1. Data Loading & Understanding"""))

cells.append(nbf.v4.new_code_cell("""# Load the generated synthetic dataset
df = pd.read_csv('icu_dataset.csv')
display(df.head())"""))

cells.append(nbf.v4.new_code_cell("""# Display basic info and statistics
print("Dataset Shape:", df.shape)
print("\\nDataset Info:")
display(df.info())
print("\\nSummary Statistics:")
display(df.describe(include='all'))"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. Data Quality Checks & Cleaning"""))

cells.append(nbf.v4.new_code_cell("""# Check for missing values
print("Missing values per column:\\n", df.isnull().sum())

# Check for duplicates
print("\\nNumber of duplicate rows:", df.duplicated().sum())"""))

cells.append(nbf.v4.new_code_cell("""# Clean boolean/category variations in 'icu_admission'
df['icu_admission'] = df['icu_admission'].replace({'Y': 'Yes', 'N': 'No'})

# Handle missing ages by taking the median
df.loc[df['age'].isnull(), 'age'] = df['age'].median()

# Handle missing discharge dates (drop or impute)
df = df.dropna(subset=['discharge_date'])

# Convert date columns to datetime objects
df['admission_date'] = pd.to_datetime(df['admission_date'])
df['discharge_date'] = pd.to_datetime(df['discharge_date'])

# Feature Engineering: Calculate total hospital stay duration
df['stay_duration'] = (df['discharge_date'] - df['admission_date']).dt.days

# Data Validation: Ensure no negative stay duration
df = df[df['stay_duration'] > 0]

print("Cleaned Dataset Shape:", df.shape)"""))

cells.append(nbf.v4.new_markdown_cell("""## 3. Exploratory Data Analysis (EDA)"""))

cells.append(nbf.v4.new_code_cell("""# 1. Age Distribution
plt.figure(figsize=(10, 5))
sns.histplot(df['age'], bins=30, kde=True, color='teal')
plt.title('Age Distribution of Patients', fontsize=14)
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""**Insight:** The majority of patients are normally distributed around the age of 65. The volume of patients decreases for younger ages."""))

cells.append(nbf.v4.new_code_cell("""# 2. Diagnosis Breakdown and ICU Admission
plt.figure(figsize=(12, 6))
sns.countplot(data=df, x='diagnosis', hue='icu_admission', palette='Set2', order=df['diagnosis'].value_counts().index)
plt.title('Patient Diagnoses vs. ICU Admission', fontsize=14)
plt.xlabel('Diagnosis Primary')
plt.ylabel('Number of Patients')
plt.legend(title='ICU Admission')
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""**Insight:** Pneumonia and Sepsis represent the highest overall admissions. Sepsis patients almost universally require ICU admission, highlighting the severity and resource intensity of the diagnosis."""))

cells.append(nbf.v4.new_code_cell("""# 3. ICU Demand Trends Over Time
icu_patients = df[df['icu_admission'] == 'Yes'].copy()
icu_patients['admission_month'] = icu_patients['admission_date'].dt.to_period('M')

monthly_icu = icu_patients.groupby('admission_month').size()

plt.figure(figsize=(12, 5))
monthly_icu.plot(kind='line', marker='o', color='coral', linewidth=2)
plt.title('ICU Admission Trends Over Time', fontsize=14)
plt.xlabel('Month')
plt.ylabel('Number of ICU Admissions')
plt.grid(True)
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""**Insight:** ICU demand remains relatively stable over the observed year, though slight periodic variations exist."""))

cells.append(nbf.v4.new_code_cell("""# 4. Length of Stay Outliers (Boxplot)
plt.figure(figsize=(10, 6))
sns.boxplot(data=icu_patients, x='diagnosis', y='stay_duration', palette='Pastel1')
plt.title('ICU Stay Duration Distribution by Diagnosis', fontsize=14)
plt.xlabel('Diagnosis')
plt.ylabel('Stay Duration (Days)')
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""**Insight:** Sepsis and Pneumonia cases generally have higher medians and more variability/outliers in stay duration, corroborating their complexity."""))

cells.append(nbf.v4.new_markdown_cell("""## 4. Feature Engineering & Key Performance Indicators (KPIs)"""))

cells.append(nbf.v4.new_code_cell("""# Calculate KPIs
total_patients = len(df)
icu_utilization_rate = len(icu_patients) / total_patients * 100
avg_icu_stay = icu_patients['stay_duration'].mean()
mortality_rate = (len(df[df['outcome'] == 'Deceased']) / total_patients) * 100
ventilator_usage_rate = (len(icu_patients[icu_patients['ventilator_used'] == 'Yes']) / len(icu_patients)) * 100

print(f"--- Key Performance Indicators ---")
print(f"ICU Utilization Rate:     {icu_utilization_rate:.2f}%")
print(f"Average ICU Stay Duration:{avg_icu_stay:.2f} Days")
print(f"Overall Mortality Rate:   {mortality_rate:.2f}%")
print(f"Ventilator Usage in ICU:  {ventilator_usage_rate:.2f}%")"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. Advanced Analysis: High-Risk Identifiers (Correlation Heatmap)"""))

cells.append(nbf.v4.new_code_cell("""# Encode categorical variables for correlation analysis
corr_df = df.copy()
corr_df['is_icu'] = (corr_df['icu_admission'] == 'Yes').astype(int)
corr_df['is_deceased'] = (corr_df['outcome'] == 'Deceased').astype(int)
corr_df['is_vent'] = (corr_df['ventilator_used'] == 'Yes').astype(int)
corr_df['is_male'] = (corr_df['gender'] == 'Male').astype(int)

# Select numerical columns
correlation_matrix = corr_df[['age', 'stay_duration', 'is_icu', 'is_deceased', 'is_vent', 'is_male']].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='RdBu', fmt='.2f', vmin=-1, vmax=1)
plt.title('Correlation Heatmap of Key Features', fontsize=14)
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""**Analytical Understanding:**
1. **Ventilator Usage & Mortality**: A strong positive correlation exists between ventilator usage and mortality rates, confirming that ventilated patients represent a high-risk group.
2. **Age & Mortality**: Age positively correlates with mortality. Older patients are statistically more vulnerable.
3. **ICU & Ventilators**: High correlation here is expected, as mechanical ventilators are largely an ICU resource.

### Final Conclusion:
Our analytics indicate that **Sepsis** and **Pneumonia** are the primary drivers of ICU utilization and ventilator demand. High-risk groups include patients over the age of 70, particularly those assigned a ventilator upon admission. Hospitals can use this data to preemptively manage resource allocation upon detecting spikes in primarily respiratory or systematic infection cases."""))

nb['cells'] = cells
with open('ICU_Utilization_Pattern_Analysis.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Generated required files successfully.")
