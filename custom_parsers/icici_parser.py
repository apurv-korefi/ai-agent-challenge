import pdfplumber
import pandas as pd
import numpy as np

def parse(pdf_path: str) -> pd.DataFrame:
    required_cols = ['Date', 'Description', 'Debit Amt', 'Credit Amt', 'Balance']
    all_frames = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                if not table:
                    continue
                header, *rows = table
                df = pd.DataFrame(rows, columns=[c.strip() for c in header])
                # Standardise column names
                rename_map = {}
                for col in df.columns:
                    lc = col.lower()
                    if 'date' in lc:
                        rename_map[col] = 'Date'
                    elif any(x in lc for x in ('description', 'details', 'narration')):
                        rename_map[col] = 'Description'
                    elif 'debit' in lc:
                        rename_map[col] = 'Debit Amt'
                    elif 'credit' in lc:
                        rename_map[col] = 'Credit Amt'
                    elif 'balance' in lc:
                        rename_map[col] = 'Balance'
                df = df.rename(columns=rename_map)
                # Keep only required columns, fill missing with NaN
                for col in required_cols:
                    if col not in df.columns:
                        df[col] = np.nan
                df = df[required_cols]
                # Clean numeric columns
                for col in ['Debit Amt', 'Credit Amt', 'Balance']:
                    df[col] = df[col].astype(str).str.replace(',', '', regex=False)
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                all_frames.append(df)

    if not all_frames:
        return pd.DataFrame(columns=required_cols)

    result = pd.concat(all_frames, ignore_index=True)
    result = result[required_cols]
    return result