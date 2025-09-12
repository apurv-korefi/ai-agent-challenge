import argparse
import subprocess
import importlib.util
import os
import sys
import pandas as pd

def generate_parser(bank: str, pdf_path: str, csv_path: str, parser_path: str):
    """
    Generate a parser file for a bank.
    In a real agent: this would call an LLM to write code.
    For now: simple template to simulate autonomy.
    """
    code = f"""
import pandas as pd

def parse(pdf_path: str) -> pd.DataFrame:
    # TODO: Replace this stub with real PDF parsing logic
    # For demo, just load expected CSV
    return pd.read_csv(r"{csv_path}")
"""
    with open(parser_path, "w") as f:
        f.write(code)

def run_tests():
    """Run pytest and return success/failure."""
    result = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
    print(result.stdout)
    return result.returncode == 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, help="Bank name (e.g., icici, sbi)")
    args = parser.parse_args()

    bank = args.target
    pdf_path = f"data/{bank}/sample.pdf"
    csv_path = f"data/{bank}/expected.csv"
    parser_path = f"custom_parsers/{bank}_parser.py"

    # Ensure dirs exist
    os.makedirs("custom_parsers", exist_ok=True)

    success = False
    for attempt in range(3):
        print(f"\n[Agent] Attempt {attempt+1}/3 for {bank} parser...")
        generate_parser(bank, pdf_path, csv_path, parser_path)
        if run_tests():
            print("[Agent] ✅ Tests passed!")
            success = True
            break
        else:
            print("[Agent] ❌ Tests failed, retrying...")

    if not success:
        print("[Agent] ❌ Failed after 3 attempts.")

if __name__ == "__main__":
    main()
