# Data Dictionary: ICU Utilization Dataset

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
