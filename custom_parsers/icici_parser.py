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
    parts = re.split(r"\s{2,}|\||,", line)
    return [p for p in parts if p]
