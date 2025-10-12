import re
import pdfplumber
import pandas as pd
import numpy as np

def parse(pdf_path: str) -> pd.DataFrame:
    """
    Parse a bank statement PDF using a text-first strategy and return a DataFrame
    with columns: DATE, NARRATION, CHQ.NO., WITHDRAWAL (DR), DEPOSIT (CR), BALANCE.
    """
    all_transactions = []

    # Regular expression patterns
    date_pattern = re.compile(r'^\d{2}-\d{2}-\d{4}')
    number_pattern = re.compile(r'[\d,]+(?:\.\d+)?')

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue
            lines = text.split('\n')
            i = 0
            while i < len(lines):
                line = lines[i].strip()
                if not line:
                    i += 1
                    continue

                # Check if line starts with a date
                date_match = date_pattern.match(line)
                if date_match:
                    date_str = date_match.group()
                    rest = line[len(date_str):].strip()

                    # Find first number in the rest of the line
                    num_match = number_pattern.search(rest)
                    if num_match:
                        narration_part = rest[:num_match.start()].strip()
                        numbers = number_pattern.findall(rest)
                    else:
                        narration_part = rest
                        numbers = []

                    # Determine numeric fields
                    withdrawal = deposit = balance = np.nan
                    if len(numbers) == 1:
                        withdrawal = numbers[0]
                    elif len(numbers) == 2:
                        withdrawal = numbers[0]
                        balance = numbers[1]
                    elif len(numbers) >= 3:
                        withdrawal = numbers[0]
                        deposit = numbers[1]
                        balance = numbers[2]

                    # Accumulate narration lines until next date line
                    narration_lines = [narration_part]
                    j = i + 1
                    while j < len(lines):
                        next_line = lines[j].strip()
                        if date_pattern.match(next_line):
                            break
                        if next_line:
                            narration_lines.append(next_line)
                        j += 1
                    full_narration = ' '.join(narration_lines).strip()

                    # Attempt to extract CHQ.NO. from narration if present
                    chq_no = np.nan
                    chq_match = re.search(r'\b(\d{4,10})\b', full_narration)
                    if chq_match:
                        chq_no = chq_match.group(1)

                    transaction = {
                        'DATE': date_str,
                        'NARRATION': full_narration,
                        'CHQ.NO.': chq_no,
                        'WITHDRAWAL (DR)': withdrawal,
                        'DEPOSIT (CR)': deposit,
                        'BALANCE': balance
                    }
                    all_transactions.append(transaction)
                    i = j
                else:
                    i += 1

    df = pd.DataFrame(all_transactions)

    # Clean column names
    df.columns = [col.strip() for col in df.columns]

    # Convert numeric columns
    numeric_cols = ['WITHDRAWAL (DR)', 'DEPOSIT (CR)', 'BALANCE']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(',', '', regex=False)
                .replace('', np.nan)
            )
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Convert DATE to datetime
    if 'DATE' in df.columns:
        df['DATE'] = pd.to_datetime(df['DATE'], format='%d-%m-%Y', errors='coerce')

    return df