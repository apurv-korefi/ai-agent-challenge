"""Test framework for generated parsers."""

import pytest
import pandas as pd
import importlib.util
from pathlib import Path

class TestGeneratedParsers:
    
    def test_icici_parser(self):
        """Test ICICI parser functionality."""
        self._test_parser("icici")
    
    def _test_parser(self, bank_name: str):
        """Generic parser test."""
        project_root = Path(__file__).parent.parent
        parser_file = project_root / "custom_parsers" / f"{bank_name}_parser.py"
        data_dir = project_root / "data" / bank_name
        
        # Check if parser exists
        assert parser_file.exists(), f"Parser file not found: {parser_file}"
        
        # Import parser
        spec = importlib.util.spec_from_file_location(
            f"{bank_name}_parser", parser_file
        )
        parser_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parser_module)
        
        # Check if parse function exists
        assert hasattr(parser_module, 'parse'), "parse function not found in parser"
        
        # Find test files
        pdf_files = list(data_dir.glob("*.pdf"))
        csv_files = list(data_dir.glob("*.csv"))
        
        assert pdf_files, f"No PDF file found in {data_dir}"
        assert csv_files, f"No CSV file found in {data_dir}"
        
        # Run parser
        result_df = parser_module.parse(str(pdf_files[0]))
        expected_df = pd.read_csv(csv_files[0])
        
        # Verify structure
        assert isinstance(result_df, pd.DataFrame), "Parser must return DataFrame"
        assert not result_df.empty, "Parser returned empty DataFrame"
        assert set(result_df.columns) == set(expected_df.columns), \
            f"Column mismatch. Expected: {list(expected_df.columns)}, Got: {list(result_df.columns)}"
        
        print(f"✅ {bank_name.upper()} parser test passed!")
