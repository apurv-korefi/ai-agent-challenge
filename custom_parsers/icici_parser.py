import pdfplumber
import pandas as pd
import numpy as np
import re

def parse(pdf_path: str) -> pd.DataFrame:
    """
    Parses a bank statement PDF to extract transaction data into a pandas DataFrame.

    Args:
        pdf_path (str): The path to the bank statement PDF file.

    Returns:
        pd.DataFrame: A DataFrame containing the extracted transaction data
                      with columns: Date, Description, Debit Amt, Credit Amt, Balance.
                      Missing numeric values are represented as the string 'nan'.
    """
    all_transactions = []
    
    # Define possible header names to make the parser robust to variations
    possible_date_headers = ['DATE', 'DATE OF TRANSACTION']
    possible_desc_headers = ['DESCRIPTION', 'PARTICULARS']
    possible_debit_headers = ['WITHDRAWAL', 'DEBIT AMT', 'DEBIT AMOUNT']
    possible_credit_headers = ['DEPOSIT', 'CREDIT AMT', 'CREDIT AMOUNT']
    possible_balance_headers = ['BALANCE']

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            
            for table in tables:
                if not table or not table[0]:  # Ensure table is not empty
                    continue
                
                header_row_index = -1
                
                # Identify the header row of the transaction table
                for i, row in enumerate(table):
                    if row:
                        # Clean and uppercase row cells for header matching
                        upper_row_cells = [str(cell).upper().strip() if cell else '' for cell in row]
                        
                        # Check for presence of key header terms
                        found_date = any(any(ph in cell for ph in possible_date_headers) for cell in upper_row_cells)
                        found_desc = any(any(ph in cell for ph in possible_desc_headers) for cell in upper_row_cells)
                        found_debit_or_credit = any(any(ph in cell for ph in possible_debit_headers + possible_credit_headers) for cell in upper_row_cells)
                        found_balance = any(any(ph in cell for ph in possible_balance_headers) for cell in upper_row_cells)
                        
                        # A robust check: requires Date, Description, either Debit/Credit, and Balance headers
                        # And ensure it's a plausible table header row with at least 4 relevant columns.
                        if found_date and found_desc and found_debit_or_credit and found_balance and len(row) >= 4:
                            header_row_index = i
                            break
                
                if header_row_index == -1:
                    continue  # Not the transaction table, or header not found in this table
                
                header = [str(col).strip() if col else '' for col in table[header_row_index]]
                
                # Map actual header indices to desired CSV column names
                column_indices = {
                    'Date': None,
                    'Description': None,
                    'Debit Amt': None,
                    'Credit Amt': None,
                    'Balance': None,
                }
                
                # Populate column_indices with the index of each required column
                for h_idx, h_name in enumerate(header):
                    if any(ph in h_name.upper() for ph in possible_date_headers) and column_indices['Date'] is None:
                        column_indices['Date'] = h_idx
                    elif any(ph in h_name.upper() for ph in possible_desc_headers) and column_indices['Description'] is None:
                        column_indices['Description'] = h_idx
                    # Debit and Credit can sometimes be labeled vaguely or combined, but typically have distinct columns
                    elif any(ph in h_name.upper() for ph in possible_debit_headers) and column_indices['Debit Amt'] is None:
                        column_indices['Debit Amt'] = h_idx
                    elif any(ph in h_name.upper() for ph in possible_credit_headers) and column_indices['Credit Amt'] is None:
                        column_indices['Credit Amt'] = h_idx
                    elif any(ph in h_name.upper() for ph in possible_balance_headers) and column_indices['Balance'] is None:
                        column_indices['Balance'] = h_idx
                
                # Ensure all required columns' indices were successfully mapped
                required_cols = ['Date', 'Description', 'Debit Amt', 'Credit Amt', 'Balance']
                if not all(column_indices[col] is not None for col in required_cols):
                    continue  # Skip this table if it lacks full column mapping
                
                # Determine the maximum index we need to access in a row to prevent IndexError
                max_col_idx_to_check = -1
                for idx_val in column_indices.values():
                    if idx_val is not None:
                        max_col_idx_to_check = max(max_col_idx_to_check, idx_val)
                
                # Helper function to parse amount fields (Debit, Credit, Balance)
                def parse_amount(value_str):
                    if value_str:
                        cleaned_value = value_str.replace(',', '').strip()
                        try:
                            # Convert to float then back to string to standardize format (e.g., '1935.3' instead of '1935.30')
                            return str(float(cleaned_value))
                        except ValueError:
                            return np.nan  # Not a valid number
                    return np.nan  # Empty string/None
                
                # Process rows after the header
                for row_idx in range(header_row_index + 1, len(table)):
                    row_data = table[row_idx]
                    
                    # Skip rows that are empty or do not have enough columns based on identified headers
                    if not row_data or len(row_data) <= max_col_idx_to_check:
                        continue
                    
                    transaction = {}
                    
                    # Extract Date
                    date_val_idx = column_indices['Date']
                    date_str = (str(row_data[date_val_idx]).strip() if date_val_idx < len(row_data) and row_data[date_val_idx] else '')
                    
                    # Primary check: A transaction must start with a valid date format DD-MM-YYYY.
                    if not re.match(r'^\d{2}-\d{2}-\d{4}$', date_str):
                        # This might be a multi-line description continuation from the previous transaction.
                        if all_transactions:  # If there are previous transactions
                            last_transaction = all_transactions[-1]
                            desc_val_idx = column_indices['Description']
                            current_desc_part = (str(row_data[desc_val_idx]).strip() if desc_val_idx < len(row_data) and row_data[desc_val_idx] else '')
                            
                            # Heuristic: If this row's description column has content AND
                            # the amount columns (Debit, Credit, Balance) are empty,
                            # it's likely a continuation of the description of the last transaction.
                            
                            is_amount_cols_empty = True
                            for col_name in ['Debit Amt', 'Credit Amt', 'Balance']:
                                col_idx = column_indices[col_name]
                                if col_idx < len(row_data) and row_data[col_idx] and str(row_data[col_idx]).strip():
                                    # If any amount column has content, it's not a pure description continuation
                                    is_amount_cols_empty = False
                                    break

                            if current_desc_part and is_amount_cols_empty:
                                # Append to the last transaction's description
                                last_transaction['Description'] += ' ' + current_desc_part
                                # Clean up multiple spaces, newlines, etc. in the description
                                last_transaction['Description'] = re.sub(r'\s+', ' ', last_transaction['Description']).strip()
                                continue  # This row was a description continuation, move to the next PDF row.
                        
                        continue  # Not a valid transaction line and not a description continuation
                    
                    # Process this as a new transaction
                    transaction['Date'] = date_str
                    
                    # Extract Description
                    desc_val_idx = column_indices['Description']
                    transaction['Description'] = (str(row_data[desc_val_idx]).strip() if desc_val_idx < len(row_data) and row_data[desc_val_idx] else '')
                    
                    # Extract and parse Debit Amt
                    debit_val_idx = column_indices['Debit Amt']
                    debit_str = (str(row_data[debit_val_idx]).strip() if debit_val_idx < len(row_data) and row_data[debit_val_idx] else '')
                    transaction['Debit Amt'] = parse_amount(debit_str)
                        
                    # Extract and parse Credit Amt
                    credit_val_idx = column_indices['Credit Amt']
                    credit_str = (str(row_data[credit_val_idx]).strip() if credit_val_idx < len(row_data) and row_data[credit_val_idx] else '')
                    transaction['Credit Amt'] = parse_amount(credit_str)
                        
                    # Extract and parse Balance
                    balance_val_idx = column_indices['Balance']
                    balance_str = (str(row_data[balance_val_idx]).strip() if balance_val_idx < len(row_data) and row_data[balance_val_idx] else '')
                    transaction['Balance'] = parse_amount(balance_str)
                    
                    all_transactions.append(transaction)
    
    # Create DataFrame from the list of extracted transactions
    df = pd.DataFrame(all_transactions)
    
    # Reorder columns to match the exact CSV preview order
    column_order = ['Date', 'Description', 'Debit Amt', 'Credit Amt', 'Balance']
    df = df[column_order]
    
    # Final cleanup for missing values as per the specific requirement:
    # Convert np.nan or empty strings in 'Debit Amt', 'Credit Amt', and 'Balance' to the string 'nan'.
    for col in ['Debit Amt', 'Credit Amt', 'Balance']:
        df[col] = df[col].apply(lambda x: 'nan' if pd.isna(x) or (isinstance(x, str) and x.strip() == '') else str(x))
    
    return df