import re
import pdfplumber
import pandas as pd
import numpy as np

def parse(pdf_path: str) -> pd.DataFrame:
    all_transactions = []

    def clean_num(val):
        if pd.isna(val):
            return np.nan
        return pd.to_numeric(val.replace(',', ''), errors='coerce')

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue
            lines = text.split('\n')
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # Identify transaction lines that start with a date dd-mm-yyyy
                if not re.match(r'^\d{2}-\d{2}-\d{4}', line):
                    continue
                tokens = line.split()
                if len(tokens) < 4:
                    continue
                date = tokens[0]
                balance = tokens[-1]
                amount = tokens[-2]
                description = ' '.join(tokens[1:-2])

                desc_lower = description.lower()
                if 'credit' in desc_lower:
                    debit_amt = np.nan
                    credit_amt = amount
                else:
                    debit_amt = amount
                    credit_amt = np.nan

                transaction = {
                    'Date': date,
                    'Description': description,
                    'Debit Amt': clean_num(debit_amt),
                    'Credit Amt': clean_num(credit_amt),
                    'Balance': clean_num(balance)
                }
                all_transactions.append(transaction)

    df = pd.DataFrame(all_transactions)
    return df