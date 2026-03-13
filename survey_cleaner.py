import pandas as pd
import numpy as np
import json
import os

def create_messy_survey_data() -> pd.DataFrame:
    """
    Generates a messy dataset for survey results containing at least 8 data quality issues:
    NaN, None, empty strings, duplicates, wrong dtypes, inconsistent casing, extra whitespace, invalid values.
    """
    data = {
        'respondent_id': [1, 2, 3, 4, 5, 2, 7, 8, 9, 10] * 6, # Duplicates introduced intentionally (60 rows)
        'age': ['25', '34', np.nan, '-5', '200', '34', '  42  ', 'N/A', '29', '31'] * 6, # Wrong dtype, invalid values, NaN, 'N/A', extra space
        'department': ['  HR ', 'engineering', 'SALES', '', None, 'engineering', '  Marketing  ', 'hR', 'IT', 'Finance'] * 6, # Whitespace, casing, empty string, None
        'salary': ['$55,000', '65000', '72000.5', 'not a number', '48000', '65000', np.nan, '$90,000', '105000', '80000'] * 6, # Symbols, strings, wrong dtype
        'join_date': ['2022-01-15', '15/05/2021', '2023-11-01', 'xyz', '2020-02-20', '15/05/2021', '2019-07-08', '', '2023-01-01', '2022-12-12'] * 6, # Mixed format, invalid string, empty
        'satisfaction_score': [4, 5, np.nan, 2, 10, 5, 3, np.nan, 4, 1] * 6, # NaN, Invalid value (10 out of 5)
        'feedback': ['Great place!', ' Needs improvement ', ' ', 'N/A', 'ok', ' Needs improvement ', 'Excellent!!', None, 'no comment', 'Good'] * 6, # Whitespace, empty-like
        'is_remote': ['Yes', 'no', 'TRUE', 'False', np.nan, 'no', '1', '0', 'Yes', 'No'] * 6 # Inconsistent booleans
    }
    
    # Trim to 55 rows to make it 50+ rows exactly
    for key in data:
        data[key] = data[key][:55]
        
    df = pd.DataFrame(data)
    
    # Ensure it's saved to csv for the requirements
    df.to_csv('survey_results.csv', index=False)
    return df

def detect_issues(df: pd.DataFrame) -> dict:
    """
    Returns a comprehensive data quality report identifying:
    total_rows, total_missing, missing_per_column, duplicate_count, wrong_types, invalid_values
    """
    report = {}
    report['total_rows'] = len(df)
    
    # 1. Missing values (including standard NaNs)
    missing_per_col = df.isna().sum().to_dict()
    report['total_missing'] = int(df.isna().sum().sum())
    report['missing_per_column'] = missing_per_col
    
    # 2. Duplicates
    report['duplicate_count'] = int(df.duplicated().sum())
    
    # 3. Wrong types (conceptual check: objects where it should be numeric)
    wrong_types = {}
    for col in df.columns:
        if df[col].dtype == 'object':
            # Try to see if it's actually mostly numbers
            numeric_convertible = pd.to_numeric(df[col], errors='coerce').notna().sum()
            if numeric_convertible > len(df) * 0.3: # If more than 30% are numbers, but it's object
                wrong_types[col] = str(df[col].dtype)
    report['wrong_types'] = wrong_types
    
    # 4. Invalid values (business logic specific, basic heuristic here)
    invalid_values = {}
    if 'age' in df.columns:
        # Check for ages outside 18-100 after basic numeric coercion
        ages = pd.to_numeric(df['age'], errors='coerce')
        invalid_values['age'] = int(((ages < 18) | (ages > 100)).sum())
    if 'satisfaction_score' in df.columns:
        scores = pd.to_numeric(df['satisfaction_score'], errors='coerce')
        invalid_values['satisfaction_score'] = int(((scores < 1) | (scores > 5)).sum())
        
    report['invalid_values_count'] = invalid_values
    
    return report

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the survey dataset by handling missing values, standardizing types and text, and dropping unfixable data.
    """
    df_clean = df.copy()
    
    # 1. Replace hidden NaN markers with standard np.nan
    hidden_na = ['N/A', 'n/a', 'NA', 'none', 'None', '', ' ', 'not a number', 'Unknown']
    df_clean.replace(hidden_na, np.nan, inplace=True)
    
    # 2. String operations for text standardization (.str accessors)
    str_cols = ['department', 'feedback']
    for col in str_cols:
        if df_clean[col].dtype == 'object':
            # Strip whitespace, lower case, replace multiple spaces
            df_clean[col] = df_clean[col].str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
            
    # 3. Fix types and invalid values with to_numeric
    # Clean salary first (remove $ and ,)
    if df_clean['salary'].dtype == 'object':
        df_clean['salary'] = df_clean['salary'].str.replace('$', '', regex=False).str.replace(',', '', regex=False)
    
    df_clean['salary'] = pd.to_numeric(df_clean['salary'], errors='coerce')
    df_clean['age'] = pd.to_numeric(df_clean['age'], errors='coerce')
    df_clean['satisfaction_score'] = pd.to_numeric(df_clean['satisfaction_score'], errors='coerce')
    
    # Handling invalid values natively by clipping or nullifying
    # Nullify ages outside human bounds
    df_clean.loc[(df_clean['age'] < 18) | (df_clean['age'] > 100), 'age'] = np.nan
    # Map satisfaction strictly to 1-5; set invalid to nan
    df_clean.loc[(df_clean['satisfaction_score'] < 1) | (df_clean['satisfaction_score'] > 5), 'satisfaction_score'] = np.nan
    
    # 4. Datetime conversion
    df_clean['join_date'] = pd.to_datetime(df_clean['join_date'], errors='coerce')
    
    # 5. Boolean conversion standardization
    if 'is_remote' in df_clean.columns:
        # map common string bools
        bool_mapping = {'yes': True, 'true': True, '1': True, '1.0': True,
                        'no': False, 'false': False, '0': False, '0.0': False}
        if df_clean['is_remote'].dtype == 'object':
            df_clean['is_remote'] = df_clean['is_remote'].astype(str).str.strip().str.lower().map(bool_mapping)

    # 6. Drop unfixable missing rows / Duplicates
    # Drop rows where respondent_id or critical data is entirely missing
    df_clean.drop_duplicates(inplace=True)
    df_clean.dropna(subset=['respondent_id'], inplace=True)
    
    # 7. Fill missing values (Strategy justification)
    # Strategy for 'age': Use median as age distributions can be skewed by extremely young/old workers.
    # We only fill if we have a reasonable sample.
    age_median = df_clean['age'].median()
    df_clean['age'] = df_clean['age'].fillna(age_median)
    
    # Strategy for 'salary': Fill with median grouped by department if possible, else global median.
    # Grouped imputation is better because salary correlates highly with department.
    df_clean['salary'] = df_clean.groupby('department')['salary'].transform(lambda x: x.fillna(x.median()))
    # For any remaining salary nulls, fill with global median
    df_clean['salary'] = df_clean['salary'].fillna(df_clean['salary'].median())
    
    # Strategy for 'department': Categorical string, so fill with the mode (most common), or 'unknown'
    # We choose 'unknown' to avoid misassigning departments to unclassified workers.
    df_clean['department'] = df_clean['department'].fillna('unknown')
    
    # Strategy for 'satisfaction_score': Fills with median vs mean (using median safely retains ordinal scale 1-5 integer-like logic)
    df_clean['satisfaction_score'] = df_clean['satisfaction_score'].fillna(df_clean['satisfaction_score'].median())
    
    # Strategy for 'feedback': Categorical free-text, missing equals no feedback. Fill with 'no feedback provided'.
    df_clean['feedback'] = df_clean['feedback'].fillna('no feedback provided')
    
    # Strategy for 'is_remote': Fill with the mode as Most people are likely following one standard policy.
    remote_mode = df_clean['is_remote'].mode()[0] if not df_clean['is_remote'].mode().empty else False
    df_clean['is_remote'] = df_clean['is_remote'].fillna(remote_mode)
    
    # Date missing values remain as NaT, as filling dates with a wrong mean can severely mess up time series logic.
    return df_clean

def compare_and_export(df_original: pd.DataFrame, df_clean: pd.DataFrame, report: dict):
    print("=== DATA QUALITY PIPELINE RESULTS ===\n")
    print(f"Original Rows: {len(df_original)} | Cleaned Rows: {len(df_clean)}")
    print(f"Original Nulls: {df_original.isna().sum().sum()} | Cleaned Nulls: {df_clean.isna().sum().sum()}")
    print("\n--- Dtypes Before ---")
    print(df_original.dtypes)
    print("\n--- Dtypes After ---")
    print(df_clean.dtypes)
    print(f"\nMemory Usage Before: {df_original.memory_usage(deep=True).sum()} bytes")
    print(f"Memory Usage After:  {df_clean.memory_usage(deep=True).sum()} bytes")
    
    # Export report to JSON mapping int to standard python float/int if needed
    with open('data_quality_report.json', 'w') as f:
        json.dump(report, f, indent=4)
        
    df_clean.to_csv('cleaned_survey.csv', index=False)
    print("\nExports completed: 'cleaned_survey.csv' and 'data_quality_report.json'")

if __name__ == "__main__":
    df_messy = create_messy_survey_data()
    issues_report = detect_issues(df_messy)
    df_cleaned = clean_data(df_messy)
    compare_and_export(df_messy, df_cleaned, issues_report)
