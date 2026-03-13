# Part D: AI-Augmented Task Evaluation

## 1. Exact Prompt
"Write a Python function that takes a messy Pandas DataFrame and automatically cleans it: detect and replace hidden missing values ('N/A', '', 'null', 'None'), convert object columns to appropriate types (numeric or datetime), standardize text columns (strip, lower), and remove duplicate rows. Return the cleaned DataFrame and a summary of all changes made."

## 2. AI Output (Function)
```python
import pandas as pd
import numpy as np

def auto_clean_dataframe(df):
    changes = []
    df_clean = df.copy()
    
    # 1. Replace hidden missing values
    missing_vals = ['N/A', '', 'null', 'None', 'NULL']
    for val in missing_vals:
        count = (df_clean == val).sum().sum()
        if count > 0:
            df_clean = df_clean.replace(val, np.nan)
            changes.append(f"Replaced {count} instances of '{val}' with NaN.")
            
    # 2. Remove duplicates
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    if len(df_clean) < initial_rows:
        changes.append(f"Removed {initial_rows - len(df_clean)} duplicate rows.")
        
    # 3. Standardize text and convert types
    for col in df_clean.columns:
        if df_clean[col].dtype == 'object':
            # Text cleaning
            if df_clean[col].apply(lambda x: isinstance(x, str)).any():
                df_clean[col] = df_clean[col].str.strip().str.lower()
                changes.append(f"Standardized text in column '{col}'.")
            
            # Numeric conversion
            try:
                numeric_col = pd.to_numeric(df_clean[col], errors='coerce')
                if numeric_col.notna().sum() > 0:
                    df_clean[col] = numeric_col
                    changes.append(f"Converted column '{col}' to numeric.")
            except: pass
                
            # Datetime conversion
            try:
                if 'date' in col.lower() or 'time' in col.lower():
                    df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')
                    changes.append(f"Converted column '{col}' to datetime.")
            except: pass
                
    return df_clean, changes
```

## 3. Critical Evaluation
The AI-generated function provides a decent baseline for generalized cleaning but lacks the nuance required for production-level data science. 

**Strengths:**
It successfully automates repetitive tasks like stripping strings and replacing common null markers. The change tracking log is helpful for auditing the process.

**Weaknesses & Edge Cases:**
1. **Performance:** The function uses `df.apply` and loops over columns which is inefficient for 1M+ rows. A better approach would use vectorized operations.
2. **Type Ambiguity:** The "try-except" numeric conversion heuristic can be dangerous. It might convert an alphanumeric ID column to NaN if it misinterprets a few numbers at the start. It also doesn't handle mixed date formats well (e.g., US vs UK formats), which `pd.to_datetime` often struggles with without specific hints.
3. **Fill Strategy:** Most notably, it applies **no** fill strategy. It merely converts missing markers to NaNs but leaves the data incomplete. A robust cleaner should offer options like median/mode imputation or KNN-based filling.
4. **Edge Cases:** It would likely fail or produce `SettingWithCopyWarning` on complex slices. It also lacks support for categorical types or memory optimization (e.g., converting large strings to 'category' dtypes).

**Improvement Ideas:**
I would improve this by adding parameter-driven imputation (e.g., `impute_method='median'`), implementing more robust regex for currency/numeric string cleaning, and using `df.memory_usage` to validate if column downcasting (e.g. `int64` to `int32`) is possible for performance.
