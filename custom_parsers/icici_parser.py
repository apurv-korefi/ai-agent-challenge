"""
icici_parser.py
Manual parser for the ICICI sample statements used by the tests.

Contract: parse(pdf_path: str) -> pd.DataFrame with columns:
    Date, Description, Debit Amt, Credit Amt, Balance
(tries to normalize dates and numeric columns so equality with CSV succeeds)
"""
from __future__ import annotations
from typing import List
from pathlib import Path
import re
import pandas as pd

try:
    import pdfplumber
except Exception as e:
    raise RuntimeError("pdfplumber is required: pip install pdfplumber") from e

EXPECTED = ["Date", "Description", "Debit Amt", "Credit Amt", "Balance"]


def _is_header_row(cells: List[str]) -> bool:
    # header row often contains words like 'Date' and 'Description'
    joined = " ".join(cells).lower()
    return "date" in joined and "description" in joined


def _looks_like_date(text: str) -> bool:
    text = (text or "").strip()
    # basic date patterns: dd-mm-yyyy or dd/mm/yyyy or dd.mm.yyyy or yyyy-mm-dd
    return bool(re.match(r"^\d{1,2}[-/\.]\d{1,2}[-/\.]\d{2,4}$", text) or re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$", text))


def _clean_num(s: str):
    if s is None:
        return pd.NA
    s = str(s).strip()
    if s == "" or s.lower() in {"-", "na", "n/a"}:
        return pd.NA
    # remove currency symbols and common words, parentheses, commas
    s = re.sub(r"[^\d\.\-]", "", s)
    if s == "" or s == "-" or s == ".":
        return pd.NA
    try:
        return float(s)
    except Exception:
        return pd.NA


def parse(pdf_path: str) -> pd.DataFrame:
    pdf_path = str(pdf_path)
    rows: List[List[str]] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            # Try table extraction first
            table = None
            try:
                table = page.extract_table()
            except Exception:
                table = None

            if table:
                for r in table:
                    # each r is list of cells (may contain None)
                    cells = [("" if c is None else str(c)).strip() for c in r]
                    if not any(cells):
                        continue
                    rows.append(cells)
                continue

            # fallback: text extraction + split lines
            text = page.extract_text() or ""
            for line in text.splitlines():
                # collapse multiple spaces as column separator
                parts = re.split(r"\s{2,}|\t", line)
                parts = [p.strip() for p in parts if p and p.strip()]
                if parts:
                    rows.append(parts)

    # convert rows -> records based on EXPECTED columns
    records = []
    for r in rows:
        if not r:
            continue
        # skip watermark / footer / junk lines
        joined = " ".join(r).lower()
        if "chatgpt" in joined or "powered" in joined or "karbon" in joined:
            continue
        # skip explicit header rows
        if _is_header_row(r):
            continue
        # if row starts with a non-date and the first column looks like a header, skip
        if r and r[0].strip().lower() in {"date", "transaction date"}:
            continue

        # attempt to align by finding first date-like token
        # find index of first token that looks like a date
        date_idx = None
        for i, tok in enumerate(r[:3]):  # usually date in first 3 tokens
            if _looks_like_date(tok):
                date_idx = i
                break

        if date_idx is None:
            # if no date found, skip very short or obviously junk rows
            if len(r) < 2:
                continue

        # alignment strategy: if date found, treat tokens from date_idx as the main row
        tokens = r[date_idx:] if date_idx is not None else r

        # now map tokens left-to-right to EXPECTED
        rec = {c: "" for c in EXPECTED}
        for i, val in enumerate(tokens[: len(EXPECTED)]):
            rec[EXPECTED[i]] = val

        records.append(rec)

    if not records:
        # return empty dataframe with expected columns
        return pd.DataFrame(columns=EXPECTED)

    df = pd.DataFrame.from_records(records)[EXPECTED]

    # drop rows that are entirely empty
    df = df.dropna(how="all").reset_index(drop=True)

    # Normalize date column to dd-mm-YYYY strings if possible
    if "Date" in df.columns:
        try:
            df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
            # format back to same representation used in CSV: dd-mm-YYYY
            df["Date"] = df["Date"].dt.strftime("%d-%m-%Y")
        except Exception:
            # fallback: keep original strings
            pass

    # Normalize numeric columns: any column with 'amt' or 'balance' in name
    for col in df.columns:
        ln = col.lower()
        if "amt" in ln or "amount" in ln or "balance" in ln:
            df[col] = df[col].apply(_clean_num)
            # convert dtype to float64 (NaN for missing)
            df[col] = pd.to_numeric(df[col], errors="coerce").round(2)

    # Remove boring header duplicates (sometimes first data row repeats header)
    if len(df) >= 1:
        first_row = df.iloc[0].astype(str).str.lower().tolist()
        if "date" in first_row or "description" in first_row:
            df = df.drop(index=0).reset_index(drop=True)

    return df
