#!/usr/bin/env python3
"""
Agent-as-Coder: simple self-fixing agent that writes a parser file and runs tests.
Usage:
    python agent.py --target icici
"""

from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
from typing import Optional

MAX_ITERS = 3

ROOT = Path(__file__).parent.resolve()
PARSERS_DIR = ROOT / "custom_parsers"
DATA_DIR = ROOT / "data"

def run_pytest() -> bool:
    try:
        subprocess.check_call([sys.executable, "-m", "pytest", "-q"], cwd=str(ROOT))
        return True
    except subprocess.CalledProcessError:
        return False

def write_parser(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    print(f"📝 Wrote parser: {path}")

FIRST_TRY_TEMPLATE = '''\
# Auto-generated parser: first strategy (table extraction)
from __future__ import annotations
import pandas as pd
import pdfplumber
from typing import List

def parse(pdf_path: str) -> pd.DataFrame:
    """
    Strategy 1: try to extract tables using pdfplumber's extract_table/extract_tables.
    Returns a DataFrame with the same columns as the expected CSV if possible.
    """
    pages_tables: List[list] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            # try extract_table / extract_tables
            try:
                tables = page.extract_tables()
            except Exception:
                tables = []
            for t in tables:
                # Filter empty tables
                if t and any(any(cell for cell in row if cell and str(cell).strip()) for row in t):
                    pages_tables.append(t)

    # If we found any table-like structures, try to normalize into a DataFrame
    if pages_tables:
        # Flatten rows (take all tables' rows)
        rows = []
        for tbl in pages_tables:
            for r in tbl:
                # convert None -> '' and strip
                rows.append([("" if c is None else str(c).strip()) for c in r])
        df = pd.DataFrame(rows)
        # If header row seems present, use it
        header = df.iloc[0].tolist()
        # Simple heuristic: if header contains 'Date' or 'Description', use it
        if any("Date" in str(h) or "date" in str(h).lower() for h in header):
            df.columns = header
            df = df[1:].reset_index(drop=True)
        return df
    # Fallback: return empty df (agent will try other strategies)
    return pd.DataFrame()
'''

FALLBACK_TEMPLATE = '''\
# Auto-generated parser: fallback strategy (text + regex heuristics)
from __future__ import annotations
import pandas as pd
import pdfplumber
import re
from typing import List

DATE_RE = re.compile(r"(\\d{1,2}[/-]\\d{1,2}[/-]\\d{2,4})")

def parse(pdf_path: str) -> pd.DataFrame:
    """
    Strategy 2: extract text lines and use regex heuristics to parse rows.
    This is a generic heuristic and may need refinement for particular statements.
    """
    rows: List[list] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                # Heuristic: a line with a date is likely a transaction row
                if DATE_RE.search(line):
                    # split by 2+ spaces as separator often used in statements
                    parts = [p.strip() for p in re.split(r"\\s{2,}", line) if p.strip()]
                    # Try to map to [Date, Description, Debit/Credit, Balance] with flexible indexing
                    if len(parts) >= 3:
                        date = parts[0]
                        maybe_amounts = parts[-2:]
                        desc = " ".join(parts[1:-2]) if len(parts) > 3 else parts[1]
                        # put amounts into columns heuristically
                        amount1 = maybe_amounts[0]
                        amount2 = maybe_amounts[1] if len(maybe_amounts) > 1 else ""
                        rows.append([date, desc, amount1, amount2])
                    else:
                        # keep whole line as description if splitting failed
                        rows.append([DATE_RE.search(line).group(1), line, "", ""])
    df = pd.DataFrame(rows, columns=["Date", "Description", "Amount1", "Amount2"])
    return df
'''

PERMISSIVE_TEMPLATE = '''\
# Auto-generated parser: permissive strategy (best-effort alignment)
from __future__ import annotations
import pandas as pd
import pdfplumber
from typing import List

def parse(pdf_path: str) -> pd.DataFrame:
    """
    Strategy 3: permissive approach - extract any text tokens and return a row-wise DataFrame.
    This aims to produce a DataFrame (not necessarily aligned perfectly) so tests can compare.
    """
    rows: List[list] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            lines = (page.extract_text() or "").splitlines()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # split on multiple spaces or pipe-like separators
                cells = [c.strip() for c in __split_line(line)]
                rows.append(cells)
    # Return a DataFrame; tests compare using equals so this may still fail unless aligned with CSV
    return pd.DataFrame(rows)

def __split_line(line: str):
    import re
    parts = re.split(r"\\s{2,}|\\||,", line)
    return [p for p in parts if p]
'''

STRATEGIES = [FIRST_TRY_TEMPLATE, FALLBACK_TEMPLATE, PERMISSIVE_TEMPLATE]

def main(target: str, max_iters: int = MAX_ITERS) -> int:
    PARSERS_DIR.mkdir(exist_ok=True)
    parser_path = PARSERS_DIR / f"{target}_parser.py"

    for attempt in range(1, max_iters + 1):
        print(f"🔄 Attempt {attempt}/{max_iters}")
        # Choose strategy by attempt (0 -> first, 1 -> fallback, 2 -> permissive)
        strategy_index = min(attempt - 1, len(STRATEGIES) - 1)
        write_parser(parser_path, STRATEGIES[strategy_index])

        passed = run_pytest()
        if passed:
            print("✅ All tests passed. Agent finished.")
            return 0
        else:
            print("❌ Tests failed on attempt", attempt)
    print("❌ Max attempts reached. Agent could not generate a passing parser automatically.")
    return 1

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="target bank e.g. icici")
    args = ap.parse_args()
    sys.exit(main(args.target))
