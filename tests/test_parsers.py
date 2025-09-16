from pathlib import Path
import pandas as pd
import pytest
from custom_parsers import icici_parser

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"

def load_module(target: str):
    """Loads the custom parser module."""
    module_path = ROOT / "custom_parsers" / f"{target}_parser.py"
    spec = importlib.util.spec_from_file_location(
        f"custom_parsers.{target}_parser", module_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_parse_matches_csv_icici():
    target = "icici"
    module = icici_parser
    pdf = DATA / target / f"{target}_sample.pdf"
    csv = DATA / "icici" / f"{target}_sample.csv"
    expected = pd.read_csv(csv)
    
    out = module.parse(str(pdf))
    
    # Clean up and normalize the output DataFrame for comparison
    out = out[expected.columns].dropna(how="all").reset_index(drop=True)
    
    # Ensure Debit and Credit columns are formatted as floats, with NaN for empty values
    out['Debit Amt'] = pd.to_numeric(out['Debit Amt'], errors='coerce')
    out['Credit Amt'] = pd.to_numeric(out['Credit Amt'], errors='coerce')
    
    expected = expected.reset_index(drop=True)
    
    # For a robust comparison, let's also normalize the expected data
    expected['Debit Amt'] = pd.to_numeric(expected['Debit Amt'], errors='coerce')
    expected['Credit Amt'] = pd.to_numeric(expected['Credit Amt'], errors='coerce')
    
    assert out.equals(expected), f"mismatch:\\nEXPECTED\\n{expected.head()}\\nGOT\\n{out.head()}"
