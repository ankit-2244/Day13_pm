import pandas as pd
import numpy as np

def auto_clean_dataframe(df):
    """
    AI-generated function to automatically clean a messy DataFrame.
    """
    changes = []
    df_clean = df.copy()
    
    # 1. Detect and replace hidden missing values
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
        
    # 3. Standardize text columns and convert types
    for col in df_clean.columns:
        if df_clean[col].dtype == 'object':
            # Strip and lower text
            if df_clean[col].apply(lambda x: isinstance(x, str)).any():
                df_clean[col] = df_clean[col].str.strip().str.lower()
                changes.append(f"Standardized text in column '{col}'.")
            
            # Try numeric conversion
            try:
                numeric_col = pd.to_numeric(df_clean[col], errors='coerce')
                # If conversion didn't result in all NaNs (where there were values), apply it
                if numeric_col.notna().sum() > 0:
                    df_clean[col] = numeric_col
                    changes.append(f"Converted column '{col}' to numeric.")
            except:
                pass
                
            # Try datetime conversion
            try:
                # Basic check to see if it looks like a date
                if 'date' in col.lower() or 'time' in col.lower():
                    df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')
                    changes.append(f"Converted column '{col}' to datetime.")
            except:
                pass
                
    return df_clean, changes

if __name__ == "__main__":
    # Test with the messy survey data from Part A
    try:
        df_messy = pd.read_csv('survey_results.csv')
        print("Testing AI-generated cleaner on survey_results.csv...")
        df_cleaned, summary = auto_clean_dataframe(df_messy)
        
        print("\nChange Summary:")
        for change in summary:
            print(f"- {change}")
            
        print("\nCleaned Head:")
        print(df_cleaned.head())
        
        # Test with a simpler dataframe for comparison
        simple_mess = pd.DataFrame({
            "A": ["1", "2", "N/A"],
            "B": ["  hello ", "WORLD", ""],
            "C": ["2024-01-01", "null", "2024-02-01"]
        })
        print("\nTesting on simple messy dataframe:")
        df_simple, sum_simple = auto_clean_dataframe(simple_mess)
        print(sum_simple)
        print(df_simple)
        
    except FileNotFoundError:
        print("survey_results.csv not found. Please run Part A first.")
