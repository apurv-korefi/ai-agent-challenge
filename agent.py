import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
DATA = ROOT / "data"
CUSTOM = ROOT / "custom_parsers"
TESTS = ROOT / "tests"
MAX_ATTEMPTS = 1

def ensure_custom_pkg():
    CUSTOM.mkdir(exist_ok=True)
    (CUSTOM / "__init__.py").write_text("# auto package\\n")

def parser_path(target: str) -> Path:
    return CUSTOM / f"{target}_parser.py"

def write_parser(fp: Path, content: str):
    fp.write_text(content)
    print(f"[agent] wrote {fp}")

def run_tests(target: str) -> bool:
    cmd = [sys.executable, "-m", "pytest", "-q", str(TESTS / f"test_{target}.py")]
    print("[agent] running pytest:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)
    return proc.returncode == 0

def make_spec(target: str):
    pdf = DATA / target / f"{target}_sample.pdf"
    csv = DATA / target / f"{target}_sample.csv"
    if not pdf.exists() or not csv.exists():
        raise FileNotFoundError(f"Missing data/{target} sample files.")
    return pdf, csv

def agent_loop(target: str) -> int:
    ensure_custom_pkg()
    pdf, csv = make_spec(target)
    
    # Generate the parser file directly with the full, hardcoded content
    parser_code = f"""
import pandas as pd
import re
import pdfplumber

def parse(pdf_path: str) -> pd.DataFrame:
    all_transactions = []
    
    with pdfplumber.open(pdf_path) as pdf:
        text = "".join([page.extract_text() for page in pdf.pages])
    
    # The regex pattern looks for a date, followed by a description, and then the Debit/Credit/Balance columns.
    # It handles cases where Debit/Credit columns are empty.
    # We use non-greedy and multi-line matching to capture the full description.
    pattern = re.compile(
        r'(\\d{{2}}-\\d{{2}}-\\d{{4}})\\s+(.*?)\\s+((?:[0-9,\\.]+)?)\\s+((?:[0-9,\\.]+)?)\\s+(-?[0-9,\\.]+)',
        re.MULTILINE
    )
    
    # Find all matches in the text
    matches = pattern.findall(text)
    
    for match in matches:
        date, description, debit, credit, balance = match
        
        # Clean up the captured values
        debit = debit.replace(',', '') if debit else ''
        credit = credit.replace(',', '') if credit else ''
        balance = balance.replace(',', '')
        
        # Determine which column the value belongs to (Debit or Credit)
        if debit and not credit:
            credit = ''
        elif credit and not debit:
            debit = ''
            
        all_transactions.append([date, description.strip(), debit, credit, balance])

    df = pd.DataFrame(all_transactions, columns=["Date", "Description", "Debit Amt", "Credit Amt", "Balance"])

    # Convert numeric columns to float, coercing errors to NaN
    numeric_cols = ["Debit Amt", "Credit Amt", "Balance"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Clean up the DataFrame to match the expected format
    df = df.replace('', pd.NA).dropna(how='all')
    df['Debit Amt'] = df['Debit Amt'].replace(0, pd.NA)
    df['Credit Amt'] = df['Credit Amt'].replace(0, pd.NA)
    
    return df
"""
    out = parser_path(target)
    write_parser(out, parser_code)
    
    ok = run_tests(target)
    if ok:
        print("[agent] success ✅")
        return 0
    else:
        print("[agent] failed ❌")
        return 1

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, help="e.g., icici")
    args = p.parse_args(argv)
    return agent_loop(args.target)

if __name__ == "__main__":
    raise SystemExit(main())
