import argparse
from pathlib import Path
import sys
from importlib import util

def run_parser(bank_name: str, input_pdf: Path, output_csv: Path):
    """
    Dynamically loads and runs a specific bank parser on a new PDF file.
    """
    parser_path = Path("custom_parsers") / f"{bank_name}_parser.py"

    if not parser_path.exists():
        print(f"Error: Parser not found for '{bank_name}'.")
        print(f"Please run the agent first: python agent.py --target {bank_name}")
        sys.exit(1)

    if not input_pdf.exists():
        print(f"Error: Input PDF not found at '{input_pdf}'")
        sys.exit(1)

    try:
        # Dynamically import the generated parser module
        spec = util.spec_from_file_location(bank_name, parser_path)
        parser_module = util.module_from_spec(spec)
        spec.loader.exec_module(parser_module)
        
        print(f"-> Running '{bank_name}' parser on '{input_pdf.name}'...")
        
        # Run the parse function from the dynamically loaded module
        dataframe = parser_module.parse(str(input_pdf))
        
        # Save the output to a new CSV file
        dataframe.to_csv(output_csv, index=False)
        print(f"Success! Results saved to '{output_csv}'")

    except Exception as e:
        print(f"An error occurred during parsing: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="Runs a generated parser on a new bank statement PDF to create a CSV.",
        epilog="Example: python run_parser.py --bank icici --input /path/to/my_statement.pdf"
    )
    parser.add_argument("--bank", required=True, help="The name of the bank (e.g., 'icici', 'bob').")
    parser.add_argument("--input", required=True, type=Path, help="Path to the new PDF statement to parse.")
    parser.add_argument("--output", type=Path, help="Path to save the generated CSV file. Defaults to 'result.csv'.")
    
    args = parser.parse_args()
    
    # Determine the output path
    output_path = args.output
    if not output_path:
        output_path = Path("result.csv")

    run_parser(args.bank, args.input, output_path)

if __name__ == "__main__":
    main()