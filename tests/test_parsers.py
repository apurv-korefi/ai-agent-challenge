"""Test generated parsers"""

import pytest
import pandas as pd
import os
import importlib.util
from pathlib import Path


def test_icici_parser():
    """Test the ICICI parser"""
    parser_path = "custom_parsers/icici_parser.py"
    pdf_path = "data/icici/icici_sample.pdf"
    csv_path = "data/icici/icici_sample.csv"
    
    # Check files exist
    assert os.path.exists(parser_path), f"Parser not found: {parser_path}"
    assert os.path.exists(pdf_path), f"PDF not found: {pdf_path}"
    assert os.path.exists(csv_path), f"CSV not found: {csv_path}"
    
    # Import parser dynamically
    spec = importlib.util.spec_from_file_location("icici_parser", parser_path)
    parser_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser_module)
    
    # Run parser
    result_df = parser_module.parse(pdf_path)
    expected_df = pd.read_csv(csv_path)
    
    # Test assertions
    assert isinstance(result_df, pd.DataFrame), "Parser must return DataFrame"
    assert list(result_df.columns) == list(expected_df.columns), "Columns must match"
    assert result_df.shape[0] > 0, "Parser must extract some data"
    
    print(f"✅ Parser extracted {len(result_df)} transactions")
    print("Expected columns:", list(expected_df.columns))
    print("Result columns:", list(result_df.columns))
    print("\nSample data comparison:")
    print("Expected first row:", expected_df.iloc[0].to_dict())
    print("Result first row:", result_df.iloc[0].to_dict())


if __name__ == "__main__":
    test_icici_parser()
