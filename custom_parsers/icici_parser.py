
import pdfplumber
import pandas as pd
import numpy as np # Required for np.nan

def parse(pdf_path: str) -> pd.DataFrame:
    '''
    Parses an ICICI bank statement by iterating through all pages and concatenating tables.
    '''
    all_rows = []
    header = None

    with pdfplumber.open(pdf_path) as pdf:
        # Loop through every page in the PDF
        for page in pdf.pages:
            tables = page.extract_tables()
            if not tables:
                continue

            # Assume the last table on the page is the transaction table
            transaction_table = tables[-1]
            
            # Capture the header from the first table we find
            if header is None:
                header = [col.replace('\n', ' ').strip() for col in transaction_table[0]]
            
            # Add all data rows, skipping the header row
            all_rows.extend(transaction_table[1:])

    if not all_rows:
        return pd.DataFrame()

    raw_df = pd.DataFrame(all_rows, columns=header)
    
    # Define a mapping from PDF column names to the required CSV column names
    column_mapping = {
        'Tran Date': 'Date',
        'Transaction Details': 'Description',
        'Debit': 'Debit Amt',
        'Credit': 'Credit Amt',
        'Balance (INR)': 'Balance'
    }
    
    # Rename the columns that exist in the mapping
    df = raw_df.rename(columns=column_mapping)
    
    # Convert amount columns from string to float, handling missing values correctly
    for col in ['Debit Amt', 'Credit Amt', 'Balance']:
        if col in df.columns:
            # Replace empty strings with None, which pandas converts to NaN for numeric types.
            # Then remove commas before converting to float.
            df[col] = pd.to_numeric(
                df[col].str.replace(',', '', regex=False),
                errors='coerce' # 'coerce' will turn any parsing errors into NaT/NaN
            )
            
    # Select only the required columns in the correct order
    required_columns = ['Date', 'Description', 'Debit Amt', 'Credit Amt', 'Balance']
    # Filter out any columns that may not have been in the original PDF
    final_columns = [col for col in required_columns if col in df.columns]
    df = df[final_columns]
    
    return df
