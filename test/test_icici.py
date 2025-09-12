# tests/test_icici.py
from pathlib import Path
import importlib.util
import pandas as pd
import sys

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

def load_module(target: str):
    p = ROOT / "custom_parsers" / f"{target}_parser.py"
    spec = importlib.util.spec_from_file_location(f"{target}_parser", str(p))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # type: ignore
    return m

def test_parse_matches_csv_icici():
    target = "icici"
    module = load_module(target)
    pdf = ROOT / "data" / target / f"{target}_sample.pdf"
    csv = ROOT / "data" / target / f"{target}_sample.csv"
    expected = pd.read_csv(csv)
    out = module.parse(str(pdf))
    # align columns and drop fully-empty rows
    out = out[expected.columns].dropna(how="all").reset_index(drop=True)
    expected = expected.reset_index(drop=True)
    assert out.equals(expected), f"mismatch:\\nEXPECTED\\n{expected.head()}\\nGOT\\n{out.head()}"
