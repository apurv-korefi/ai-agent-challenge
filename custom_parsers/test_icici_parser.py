import pandas as pd
from pathlib import Path
from custom_parsers.icici_parser import parse

def test_icici_parser():
    """Tests the generated ICICI parser against the expected CSV."""
    root = Path(__file__).resolve().parents[1]
    pdf_path = root / "data" / "icici" / "icici sample.pdf"
    csv_path = root / "data" / "icici" / "result.csv"

    # Run the generated parser
    parsed_df = parse(str(pdf_path))

    # Load the expected result
    expected_df = pd.read_csv(csv_path, dtype=str).fillna("")

    # Clean the parsed dataframe for comparison
    parsed_df = parsed_df.astype(str).fillna("")
    parsed_df = parsed_df.replace("<NA>", "").replace("nan", "")
    
    # Assert that the dataframes are identical
    pd.testing.assert_frame_equal(
        parsed_df.reset_index(drop=True),
        expected_df.reset_index(drop=True)
    )