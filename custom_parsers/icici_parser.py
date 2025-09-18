import pdfplumber
import pandas as pd

def parse(pdf_path: str) -> pd.DataFrame:
    with pdfplumber.open(pdf_path) as pdf:
        all_tables = []
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                all_tables.append(table)

    combined_table = []
    for table in all_tables:
        combined_table.extend(table)

    df = pd.DataFrame(combined_table[1:], columns=combined_table[0])
    df = df[df['Date'] != 'Date']
    df = df.fillna('')
    df = df.rename(columns={'Debit': 'Debit Amt', 'Credit': 'Credit Amt'})
    df['Debit Amt'] = df['Debit Amt'].astype(str)
    df['Credit Amt'] = df['Credit Amt'].astype(str)
    df['Balance'] = df['Balance'].astype(str)

    return df