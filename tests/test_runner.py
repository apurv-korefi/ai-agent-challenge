import sys
import pandas as pd
from importlib import util
from pathlib import Path

def run_test(parser_path_str: str, pdf_path_str: str, csv_path_str: str):
    """
    Dynamically imports and runs a parser, comparing its output to a CSV.
    Exits with code 0 on success, 1 on failure.
    """
    try:
        parser_path = Path(parser_path_str)
        # Dynamically import the generated module
        spec = util.spec_from_file_location(parser_path.stem, parser_path)
        parser_module = util.module_from_spec(spec)
        spec.loader.exec_module(parser_module)
        
        print(f"-> Running generated parser: {parser_path.name}")
        generated_df = parser_module.parse(pdf_path_str)
        
        print("-> Loading expected CSV for comparison.")
        expected_df = pd.read_csv(csv_path_str)
        
        # Simple column check before detailed comparison
        if not all(col in generated_df.columns for col in expected_df.columns):
            raise ValueError(f"Column mismatch. Expected: {expected_df.columns.tolist()}, Got: {generated_df.columns.tolist()}")

        # Ensure column order and types match for a fair comparison
        generated_df = generated_df[expected_df.columns]
        generated_df = generated_df.astype(expected_df.dtypes)

        # The core assertion
        pd.testing.assert_frame_equal(generated_df, expected_df, check_dtype=False)
        
        # This print statement is now fixed
        print("Test Passed: DataFrame matches the expected CSV.")
        sys.exit(0)
        
    except Exception as e:
        # This print statement is now fixed
        print(f"Test Failed: An error occurred.\nDetails: {e}")
        sys.exit(1) # Exit with failure code

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python test_runner.py <parser_path> <pdf_path> <csv_path>")
        sys.exit(1)
    
    run_test(sys.argv[1], sys.argv[2], sys.argv[3])