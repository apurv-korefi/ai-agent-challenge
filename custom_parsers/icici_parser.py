import re
import pandas as pd
import pdfplumber

EXPECTED = ["Date", "Description", "Debit Amt", "Credit Amt", "Balance"]

def parse(pdf_path: str) -> pd.DataFrame:
    rows = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            for line in text.splitlines():
                line = line.strip()
                # Skip junk / headers
                if not line or line.startswith("Date") or "Karbon" in line:
                    continue
                # Match transaction rows: Date dd-mm-yyyy + rest
                m = re.match(r"^(\d{2}-\d{2}-\d{4})\s+(.*)$", line)
                if m:
                    parts = re.split(r"\s{2,}|\t", line)
                    parts = [p.strip() for p in parts if p.strip()]
                    if len(parts) >= 5:
                        rows.append(parts[:5])
    # Build dataframe
    df = pd.DataFrame(rows, columns=EXPECTED)
    # Convert numeric cols
    for col in ["Debit Amt", "Credit Amt", "Balance"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
