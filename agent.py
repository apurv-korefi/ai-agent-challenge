import os
import argparse
import importlib.util
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
import google.generativeai as genai

# ------------------------------------------------------------
#  Load API key from .env
# ------------------------------------------------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("❌ GEMINI_API_KEY not found in .env file")

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-2.5-flash")

# ------------------------------------------------------------
#  Function to generate parser
# ------------------------------------------------------------
def generate_parser(target, pdf_path, csv_path, parser_path, feedback=None):
    with open(csv_path, "r") as f:
        csv_preview = "\n".join(f.readlines()[:10])

    refinement_hint = f"\nFix the issue: {feedback}\n" if feedback else ""

    prompt = f"""
    You are an autonomous AI coding agent.

    Write Python code for a parser that extracts data from a bank statement PDF
    located at '{pdf_path}' and outputs a pandas DataFrame matching
    the structure and schema of the CSV below.

    Function signature (must include):
        def parse(pdf_path: str) -> pd.DataFrame

    Requirements:
    - Use pdfplumber or PyPDF2 for reading PDFs.
    - Convert extracted data into a pandas DataFrame with identical columns to CSV.
    - Return DataFrame object.
    - No CLI or test code, just the parser definition.
    - Keep code clean, minimal, and clear.
    - Give only the code nothing more than the code as i have to create the .py file using it

    CSV preview (first 10 lines):
    {csv_preview}

    {refinement_hint}
    """

    response = model.generate_content(prompt)
    parser_code = response.text or ""

    # ✅ Clean markdown code blocks before saving
    parser_code = parser_code.replace("```python", "").replace("```", "").strip()

    with open(parser_path, "w") as f:
        f.write(parser_code)

    print(f"✅ Parser generated at {parser_path}")


# ------------------------------------------------------------
#  Function to test parser output
# ------------------------------------------------------------

def test_parser(target, pdf_path, csv_path, parser_path):
    try:
        # Dynamically import the generated parser module
        spec = importlib.util.spec_from_file_location(f"{target}_parser", parser_path)
        parser_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parser_module)

        # Run the parser and load the expected CSV
        df_generated = parser_module.parse(str(pdf_path))
        df_expected = pd.read_csv(csv_path)

        # --- Normalize before comparing ---
        df_generated.columns = df_generated.columns.str.strip()
        df_expected.columns = df_expected.columns.str.strip()

        # Compare column structure first
        if list(df_generated.columns) == list(df_expected.columns):
            df_gen_norm = df_generated.reset_index(drop=True).astype(str)
            df_exp_norm = df_expected.reset_index(drop=True).astype(str)

            if df_gen_norm.equals(df_exp_norm):
                print("✅ Parser output matches expected CSV!")
                return True, None
            else:
                print("⚠️ Column names match but values differ.")
                # Find first few mismatched rows for feedback
                diff_rows = []
                min_len = min(len(df_gen_norm), len(df_exp_norm))
                for i in range(min_len):
                    if not df_gen_norm.iloc[i].equals(df_exp_norm.iloc[i]):
                        diff_rows.append({
                            "row": i,
                            "expected": df_exp_norm.iloc[i].to_dict(),
                            "generated": df_gen_norm.iloc[i].to_dict()
                        })
                    if len(diff_rows) >= 3:
                        break
                feedback_detail = (
                    f"Values differ in {len(diff_rows)} rows. "
                    f"Example differences:\n{diff_rows}"
                )
                return False, feedback_detail
        else:
            print("❌ Column structure mismatch.")
            diff_info = (
                f"Generated columns: {list(df_generated.columns)}\n"
                f"Expected columns: {list(df_expected.columns)}"
            )
            return False, diff_info

    except Exception as e:
        print(f"⚠️ Error during parser test: {e}")
        return False, str(e)


# ------------------------------------------------------------
#  Main agent loop
# ------------------------------------------------------------
def main(target):
    data_dir = Path(f"data/{target}")
    pdf_path = data_dir / f"{target} sample.pdf"
    csv_path = data_dir / f"result.csv"
    parser_dir = Path("custom_parsers")
    parser_dir.mkdir(exist_ok=True)
    parser_path = parser_dir / f"{target}_parser.py"

    success, feedback = False, None

    for attempt in range(1, 4):
        print(f"\n===== Attempt {attempt}/3 =====")
        generate_parser(target, pdf_path, csv_path, parser_path, feedback)
        success, feedback = test_parser(target, pdf_path, csv_path, parser_path)
        if success:
            break
        else:
            print(f"🔁 Refining based on feedback...\n{feedback}\n")

    if not success:
        print("⚠️ Agent could not generate a correct parser after 3 attempts.")

# ------------------------------------------------------------
#  Entry point
# ------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gemini-powered AI Agent for Karbon Challenge")
    parser.add_argument("--target", required=True, help="Bank name (e.g., icici)")
    args = parser.parse_args()
    main(args.target)

