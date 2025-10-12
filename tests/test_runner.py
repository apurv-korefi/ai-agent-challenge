import sys
import pandas as pd
from importlib import util
from pathlib import Path
import inspect

def run_structural_test(parser_path_str: str, pdf_path_str: str, sample_csv_path_str: str, password: str):
    try:
        # --- Step 1: Load and run the generated parser ---
        parser_path = Path(parser_path_str)
        spec = util.spec_from_file_location(parser_path.stem, parser_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load the parser from {parser_path_str}")
        
        parser_module = util.module_from_spec(spec)
        spec.loader.exec_module(parser_module)
        
        print(f"-> Running generated parser: {parser_path.name}")
        
        sig = inspect.signature(parser_module.parse)
        if 'password' in sig.parameters:
            generated_df = parser_module.parse(pdf_path_str, password=password if password else None)
        else:
            generated_df = parser_module.parse(pdf_path_str)

        # --- Step 2: Load the sample CSV as the blueprint ---
        print("-> Loading sample CSV as a structural blueprint.")
        blueprint_df = pd.read_csv(sample_csv_path_str)

        # --- Step 3: Perform Structural Validations ---

        # Test 1: Check if any data was extracted
        if generated_df.empty:
            raise AssertionError("The parser extracted 0 rows of data.")
        print(f"-> Data Extraction Check: PASSED ({len(generated_df)} rows extracted).")
        
        # NEW Test: Check for duplicate column names before anything else
        if generated_df.columns.has_duplicates:
            duplicates = generated_df.columns[generated_df.columns.duplicated()].tolist()
            raise AssertionError(f"The generated DataFrame has duplicate column names: {duplicates}. Please fix the parser to assign unique names to each column.")
        print("-> Duplicate Column Check: PASSED.")

        # Test 2: Check column names and order
        expected_cols = blueprint_df.columns.tolist()
        actual_cols = [col.strip() for col in generated_df.columns.tolist()]
        if expected_cols != actual_cols:
            raise AssertionError(f"Column mismatch.\nExpected: {expected_cols}\nActual:   {actual_cols}")
        print("-> Column Schema Check: PASSED.")

        # Test 3: Check data types
        try:
            generated_df.astype(blueprint_df.dtypes)
        except Exception as e:
            raise TypeError(f"Data type mismatch. Could not conform generated data to expected types.\nDetails: {e}")
        print("-> Data Type Check: PASSED.")

        print("\nSuccess! Structural Validation Passed.")
        sys.exit(0)
        
    except Exception as e:
        print(f"\nFailed: A validation error occurred.\nDetails: {e}")
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python test_runner.py <parser_path> <pdf_path> <sample_csv_path> [password]")
        sys.exit(1)
    
    password = sys.argv[4] if len(sys.argv) > 4 else ""
    run_structural_test(sys.argv[1], sys.argv[2], sys.argv[3], password)