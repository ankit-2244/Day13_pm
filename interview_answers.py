import pandas as pd
import re

# Part C: Interview Ready

"""
Q1 (Conceptual): You have a DataFrame with 1M rows. 40% of the 'income' column is missing. 
Walk through your decision-making process for handling this. 
When would you drop vs fill? What fill strategy would you use and why?

Answer: 
With 40% missing data in a 1M row dataset, we still have 600,000 valid entries, which is statistically significant.
- Drop: I would only drop the column if income is not a primary feature for the model/analysis.
  I would drop rows only if the missingness is completely random and we have enough data (but 400k rows is a lot to lose).
- Fill: Since 40% is a large chunk, filling requires caution to avoid bias.
- Strategy:
  1. Business Logic / Proxy: I'd look for correlated columns (like 'Job Title', 'Education', or 'Zip Code'). 
     If available, I'd fill based on the median income of that specific group (e.g., median income for 'Data Scientists').
  2. Median: If no proxy exists, I'd use the median (rather than mean) because income is typically skewed by outliers.
  3. Flagging: Regardless of the fill strategy, I would create a boolean indicator column 'income_is_missing' 
     to allow the model to learn that the value was imputed.
"""

def standardize_column(series):
    """
    Takes a Pandas Series of messy text and returns a clean version: 
    stripped whitespace, lowercase, multiple spaces replaced with single space, special characters removed.
    """
    # 1. Strip and lowercase
    clean = series.str.strip().str.lower()
    
    # 2. Remove special characters (keep only alphanumeric and spaces)
    # Using regex to replace anything NOT a word character or space with empty string
    clean = clean.str.replace(r'[^a-zA-Z0-9\s]', '', regex=True)
    
    # 3. Replace multiple spaces with single space
    clean = clean.str.replace(r'\s+', ' ', regex=True)
    
    # 4. Final strip in case special char removal left leading/trailing spaces
    return clean.str.strip()

# Testing Q2
test_data = ['  Hello  World!! ', '  NEW YORK  ', 'san--francisco', '   MUMBAI   ']
test_series = pd.Series(test_data)
print("Standardized Column Output:")
print(standardize_column(test_series).tolist())


# Q3 (Debug): Fixed code
def fixed_bugs():
    df = pd.DataFrame({
        "price": ["1,500", "2000", "N/A", "3,200", "abc"],
        "category": ["  Electronics ", "CLOTHING", "electronics", " Books", ""],
        "date": ["15/03/2024", "2024-07-01", "22-Nov-2024", "01/10/2024", None],
    })
    
    # Bug 1 Fix: Replace "N/A" and handle commas before conversion
    df["price"] = df["price"].str.replace(",", "", regex=False).replace("N/A", None)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    
    # Bug 2 Fix: Use & (bitwise for pandas) and wrap conditions in parentheses
    clean = df[(df["price"] > 1000) & (df["category"].str.strip() != "")]
    
    # Bug 3 Fix: Handle NaNs by setting na=False in str.contains
    # Also standardizing case to find 'electronics' correctly
    electronics = df[df["category"].str.lower().str.contains("electronics", na=False)]
    
    # Bug 4 Fix: Handle mixed formats using dayfirst=True or format='mixed' (Pandas 2.0+)
    # Since formats are ambiguous (DD/MM vs YYYY-MM-DD), 'mixed' is safest.
    df["date"] = pd.to_datetime(df["date"], format='mixed')
    
    return df, clean, electronics

if __name__ == "__main__":
    df_fixed, df_clean, df_elec = fixed_bugs()
    print("\nFixed DataFrame snippets:")
    print("Clean (Price > 1000):")
    print(df_clean)
    print("\nElectronics category:")
    print(df_elec)
    print("\nDates converted:")
    print(df_fixed["date"])
