import pandas as pd
import re
import pdfplumber

def parse(pdf_path: str) -> pd.DataFrame:
    all_transactions = []
    
    # Define column headers for validation
    expected_headers = ["Date", "Description", "Debit Amt", "Credit Amt", "Balance"]

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                # Find the start of the actual data table by looking for the header
                # This makes the parser resilient to junk text before the table
                header_row = None
                for i, row in enumerate(table):
                    # Check if the row contains the expected headers.
                    # We are flexible here because "Debit Amt" and "Credit Amt" might be single words.
                    if any("Date" in str(cell) for cell in row) and any("Description" in str(cell) for cell in row):
                        header_row = i
                        break
                
                if header_row is not None:
                    # Process the data rows after the header
                    data_rows = table[header_row + 1:]
                else:
                    # If no header is found, assume the entire table is data, or skip if it looks like junk
                    if len(table) > 1 and any("Date" in str(cell) for cell in table[0]):
                        data_rows = table[1:]
                    else:
                        continue
                
                # Process the data rows
                for row in data_rows:
                    if not row or not any(row):  # Skip empty rows
                        continue
                    
                    # Clean up data and merge multi-line descriptions
                    # This is the key to fixing the parsing error
                    cleaned_row = [str(item).replace('\n', ' ').strip() if item is not None else '' for item in row]
                    
                    # Handle rows where the description spans multiple lines and columns are shifted
                    if len(cleaned_row) < 5:
                        # Attempt to merge fragmented cells
                        full_row = ' '.join(cleaned_row)
                        # Split by consistent double spaces or other separators
                        parts = re.split(r'\s{2,}', full_row)
                        parts = [p.strip() for p in parts if p.strip()]

                        # Handle the case where Debit/Credit amounts are merged
                        if len(parts) == 4:
                            # Split the last part into Debit/Credit
                            date = parts[0]
                            desc = parts[1]
                            combined_amt = parts[2]
                            balance = parts[3]
                            if re.match(r'^-?\d+(\.\d+)?$', combined_amt):
                                if float(combined_amt) > 0:
                                    debit = combined_amt
                                    credit = ''
                                else:
                                    debit = ''
                                    credit = combined_amt
                            else:
                                debit = ''
                                credit = ''
                            parts = [date, desc, debit, credit, balance]
                        
                        if len(parts) >= 5:
                            all_transactions.append(parts)

                    else:
                        all_transactions.append(cleaned_row)

    if not all_transactions:
        return pd.DataFrame(columns=expected_headers)

    df = pd.DataFrame(all_transactions, columns=expected_headers)
    
    # Convert numeric columns, handling negative values correctly
    numeric_cols = ["Debit Amt", "Credit Amt", "Balance"]
    for col in numeric_cols:
        df[col] = df[col].replace('', '0').astype(str).str.replace(',', '').str.replace('\\(', '-').str.replace('\\)', '').astype(float)

    return df
