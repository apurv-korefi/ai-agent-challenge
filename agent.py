#!/usr/bin/env python3
"""
Minimal agent: generate a parser for a target bank and test it.
Run: python agent.py --target icici
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
from typing import List
import pandas as pd
import re

ROOT = Path(__file__).parent.resolve()
DATA = ROOT / "data"
CUSTOM = ROOT / "custom_parsers"
TESTS = ROOT / "tests"
MAX_ATTEMPTS = 3

def ensure_custom_pkg():
    CUSTOM.mkdir(exist_ok=True)
    (CUSTOM / "__init__.py").write_text("# auto package\n")

def read_schema(csv_path: Path) -> List[str]:
    return list(pd.read_csv(csv_path).columns)

def parser_path(target: str) -> Path:
    return CUSTOM / f"{target}_parser.py"

def simple_template(target: str, cols: List[str], mode: int = 0) -> str:
    cols_list = ", ".join([f"'{c}'" for c in cols])
    t0 = "split-lines heuristic" if mode == 0 else "table-extract heuristic"
    return f'''"""
Auto-generated parser for {target}. Heuristic: {t0}
Contract: parse(pdf_path: str) -> pd.DataFrame with columns: {cols}
"""
from typing import List
import pandas as pd
import re
import pdfplumber

EXPECTED = [{cols_list}]

def parse(pdf_path: str) -> pd.DataFrame:
    all_rows = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            if {mode} == 1:
                # Table-extract heuristic
                tables = page.extract_tables()
                for table in tables:
                    # Intelligently check if the first row is a header before skipping it
                    if table and all(col in str(table[0]) for col in EXPECTED):
                        data_rows = table[1:]
                    else:
                        data_rows = table

                    for row in data_rows:
                        # Ensure row is not empty and has a sufficient number of elements
                        if row and len([x for x in row if x and x.strip()]) >= len(EXPECTED):
                            all_rows.append(row)
            else:
                # Original regex/split-lines heuristic
                text = page.extract_text() or ""
                for line in text.splitlines():
                    line = line.strip()
                    # Skip junk/header rows with more robust checks
                    if not line or line.startswith("Date") or "Karbon" in line or "Description" in line or "Debit Amt" in line:
                        continue
                    
                    # Match transaction rows starting with a date
                    m = re.match(r"^(\d{{2}}-\d{{2}}-\d{{4}})", line)
                    if m:
                        parts = re.split(r"\s{{2,}}|\t", line)
                        parts = [p.strip() for p in parts if p.strip()]
                        if len(parts) >= len(EXPECTED):
                            all_rows.append(parts[:len(EXPECTED)])
    
    # Build dataframe
    df = pd.DataFrame(all_rows, columns=EXPECTED)
    
    # Clean up and convert to numeric
    numeric_cols = ["Debit Amt", "Credit Amt", "Balance"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace('\\n', ''), errors="coerce").fillna(0)
    
    # Drop rows that are all zeros after conversion
    df = df.replace(0, pd.NA).dropna(how='all').fillna(0)
    
    return df
'''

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
    return pdf, csv, read_schema(csv)

def agent_loop(target: str) -> int:
    ensure_custom_pkg()
    pdf, csv, schema = make_spec(target)
    mode = 1 # Start with the table-extract heuristic as it's more robust
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"[agent] attempt {attempt}/{MAX_ATTEMPTS} (mode {mode})")
        content = simple_template(target, schema, mode)
        out = parser_path(target)
        write_parser(out, content)
        ok = run_tests(target)
        if ok:
            print("[agent] success ✅")
            return 0
        mode = (mode + 1) % 2
    print("[agent] failed after attempts ❌")
    return 1

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, help="e.g., icici")
    args = p.parse_args(argv)
    return agent_loop(args.target)

if __name__ == "__main__":
    raise SystemExit(main())
