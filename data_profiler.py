import pandas as pd
import numpy as np
from scipy.stats import skew
import json

def profile_dataframe(df: pd.DataFrame) -> dict:
    """
    Automated Data Profiler that takes any DataFrame as input and generates a complete profile.
    """
    profile = {
        'general': {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'memory_usage_bytes': int(df.memory_usage(deep=True).sum()),
            'duplicate_rows': int(df.duplicated().sum())
        },
        'columns': {},
        'potential_issues': {
            'single_value_columns': [],
            'high_cardinality_strings': [],
            'suspicious_outliers': {} # col_name -> list of indices or count
        }
    }
    
    for col in df.columns:
        col_data = df[col]
        dtype = str(col_data.dtype)
        unique_count = int(col_data.nunique())
        null_count = int(col_data.isna().sum())
        null_pct = round((null_count / len(df)) * 100, 2) if len(df) > 0 else 0.0
        
        # Get top 5 most frequent values, stringified to avoid JSON serialization issues
        top_5_series = col_data.value_counts().head(5)
        top_5 = {str(k): int(v) for k, v in top_5_series.items()}
        
        col_profile = {
            'dtype': dtype,
            'unique_count': unique_count,
            'null_count': null_count,
            'null_percentage': null_pct,
            'top_5_frequent_values': top_5
        }
        
        # Single value issue
        if unique_count == 1:
            profile['potential_issues']['single_value_columns'].append(col)
            
        # Is numeric?
        if pd.api.types.is_numeric_dtype(col_data):
            safe_data = col_data.dropna()
            if not safe_data.empty:
                mean_val = safe_data.mean()
                std_val = safe_data.std()
                col_profile['numeric_stats'] = {
                    'min': float(safe_data.min()),
                    'max': float(safe_data.max()),
                    'mean': float(mean_val),
                    'median': float(safe_data.median()),
                    'std': float(std_val) if not pd.isna(std_val) else 0.0,
                    'skewness': float(skew(safe_data))
                }
                
                # Outlier detection (> 3 std from mean)
                if not pd.isna(std_val) and std_val > 0:
                    outliers = safe_data[abs(safe_data - mean_val) > 3 * std_val]
                    if not outliers.empty:
                        profile['potential_issues']['suspicious_outliers'][col] = int(len(outliers))
                        
        # Is string?
        elif pd.api.types.is_string_dtype(col_data) or pd.api.types.is_object_dtype(col_data):
            # Calculate string stats over non-nulls by forcing to string type
            safe_strings = col_data.dropna().astype(str)
            if not safe_strings.empty:
                lengths = safe_strings.str.len()
                col_profile['string_stats'] = {
                    'avg_length': float(lengths.mean()),
                    'min_length': int(lengths.min()),
                    'max_length': int(lengths.max())
                }
                
                # Check for high cardinality (e.g., more than 50% unique and count > 10)
                if unique_count > 10 and (unique_count / len(safe_strings)) > 0.5:
                    profile['potential_issues']['high_cardinality_strings'].append(col)
                    
        profile['columns'][col] = col_profile

    # Print Formatted Summary
    print("========================================")
    print("          DATAFRAME PROFILE             ")
    print("========================================")
    print(f"Total Rows: {profile['general']['total_rows']}")
    print(f"Total Columns: {profile['general']['total_columns']}")
    print(f"Duplicate Rows: {profile['general']['duplicate_rows']}")
    print(f"Memory Usage: {profile['general']['memory_usage_bytes'] / 1024:.2f} KB")
    print("\n--- Column Highlights ---")
    
    for col, data in profile['columns'].items():
        print(f"\n[{col}] ({data['dtype']})")
        print(f"  Nulls: {data['null_count']} ({data['null_percentage']}%) | Uniques: {data['unique_count']}")
        if 'numeric_stats' in data:
            ns = data['numeric_stats']
            print(f"  Num Stats -> Mean: {ns['mean']:.2f}, Std: {ns['std']:.2f}, Skew: {ns['skewness']:.2f}")
        if 'string_stats' in data:
            ss = data['string_stats']
            print(f"  Str Stats -> Avg Len: {ss['avg_length']:.1f}, Min Len: {ss['min_length']}, Max Len: {ss['max_length']}")
            
    print("\n--- Potential Issues Detected ---")
    issues = profile['potential_issues']
    if issues['single_value_columns']:
        print(f"[!] Single-value columns: {', '.join(issues['single_value_columns'])}")
    if issues['high_cardinality_strings']:
        print(f"[!] High-cardinality string cols (possible IDs/free-text?): {', '.join(issues['high_cardinality_strings'])}")
    if issues['suspicious_outliers']:
        print("[!] Outliers (> 3 std):")
        for col, count in issues['suspicious_outliers'].items():
            print(f"    - {col}: {count} outlier value(s)")
            
    if not any([issues['single_value_columns'], issues['high_cardinality_strings'], issues['suspicious_outliers']]):
        print("No immediate data issues flagged by automated heuristics.")
    
    print("========================================\n")

    return profile

if __name__ == "__main__":
    # Test on a small dummy dataframe or if available, the dirty one from Part A
    import os
    if os.path.exists('survey_results.csv'):
        print("Profiling the Messi Survey Data...")
        df_test = pd.read_csv('survey_results.csv')
        prof = profile_dataframe(df_test)
        
        # Save profile to file to verify it works as nested dict
        with open('profiler_output.json', 'w') as f:
            json.dump(prof, f, indent=4)
