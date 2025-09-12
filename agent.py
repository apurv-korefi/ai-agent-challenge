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
try:
    import pdfplumber
except Exception as e:
    raise RuntimeError("install pdfplumber") from e

EXPECTED = [{cols_list}]

def parse(pdf_path: str) -> pd.DataFrame:
    rows = []
    with pdfplumber.open(pdf_path) as pdf:
        for p in pdf.pages:
{"            text = p.extract_text() or '\\n'\n            for line in text.splitlines():\n                parts = re.split(r\"\\s{{2,}}|\\t\", line)\n                parts = [x.strip() for x in parts if x.strip()]\n                if len(parts) >= 1:\n                    rows.append(parts)\n" if mode==0 else "            table = p.extract_table()\n            if table:\n                for r in table:\n                    rows.append([x or '' for x in r])\n"}
    recs = []
    for r in rows:
        r = [str(x).strip() for x in r]
        d = {{c: '' for c in EXPECTED}}
        for i, v in enumerate(r[:len(EXPECTED)]):
            d[EXPECTED[i]] = v
        recs.append(d)
    return pd.DataFrame.from_records(recs)[EXPECTED]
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
    mode = 0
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
