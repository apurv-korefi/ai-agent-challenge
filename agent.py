import argparse
import pandas as pd
from pathlib import Path
import subprocess
import sys
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END
import numpy as np # Import numpy for NaN

# --- Agent State Definition ---
class AgentState(TypedDict):
    """Defines the state passed between agent nodes."""
    target_bank: str
    pdf_path: str
    csv_path: str
    plan: dict
    generated_code: str
    test_results: dict
    attempt: int
    max_attempts: int
    feedback: str
    status: str

# --- The Proven Parser (Placeholder for V0.1) ---
PROVEN_ICICI_PARSER = """
import pdfplumber
import pandas as pd
import numpy as np # Required for np.nan

def parse(pdf_path: str) -> pd.DataFrame:
    '''
    Parses an ICICI bank statement by iterating through all pages and concatenating tables.
    '''
    all_rows = []
    header = None

    with pdfplumber.open(pdf_path) as pdf:
        # Loop through every page in the PDF
        for page in pdf.pages:
            tables = page.extract_tables()
            if not tables:
                continue

            # Assume the last table on the page is the transaction table
            transaction_table = tables[-1]
            
            # Capture the header from the first table we find
            if header is None:
                header = [col.replace('\\n', ' ').strip() for col in transaction_table[0]]
            
            # Add all data rows, skipping the header row
            all_rows.extend(transaction_table[1:])

    if not all_rows:
        return pd.DataFrame()

    raw_df = pd.DataFrame(all_rows, columns=header)
    
    # Define a mapping from PDF column names to the required CSV column names
    column_mapping = {
        'Tran Date': 'Date',
        'Transaction Details': 'Description',
        'Debit': 'Debit Amt',
        'Credit': 'Credit Amt',
        'Balance (INR)': 'Balance'
    }
    
    # Rename the columns that exist in the mapping
    df = raw_df.rename(columns=column_mapping)
    
    # Convert amount columns from string to float, handling missing values correctly
    for col in ['Debit Amt', 'Credit Amt', 'Balance']:
        if col in df.columns:
            # Replace empty strings with None, which pandas converts to NaN for numeric types.
            # Then remove commas before converting to float.
            df[col] = pd.to_numeric(
                df[col].str.replace(',', '', regex=False),
                errors='coerce' # 'coerce' will turn any parsing errors into NaT/NaN
            )
            
    # Select only the required columns in the correct order
    required_columns = ['Date', 'Description', 'Debit Amt', 'Credit Amt', 'Balance']
    # Filter out any columns that may not have been in the original PDF
    final_columns = [col for col in required_columns if col in df.columns]
    df = df[final_columns]
    
    return df
"""

# --- Agent Node Functions ---
class CodeAgent:
    def __init__(self):
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentState)
        
        builder.add_node("analyze", self.analyze_node)
        builder.add_node("generate", self.generate_node)
        builder.add_node("test", self.test_node)
        
        builder.set_entry_point("analyze")
        builder.add_edge("analyze", "generate")
        builder.add_edge("generate", "test")
        
        builder.add_conditional_edges(
            "test",
            self.should_continue,
            {"end": END, "retry": "generate"} # In V0.1, it will always end.
        )
        return builder.compile()

    def analyze_node(self, state: AgentState) -> AgentState:
        print("1. ANALYZING source files...")
        try:
            df = pd.read_csv(state["csv_path"])
            plan = {
                "columns": df.columns.tolist(),
                "sample_rows": df.head(2).to_string(),
            }
            print(f"-> Analysis complete. Target columns: {plan['columns']}")
            return {**state, "plan": plan}
        except Exception as e:
            print(f"-> Analysis failed: {e}")
            return {**state, "feedback": f"Failed to analyze CSV: {e}"}

    def generate_node(self, state: AgentState) -> AgentState:
        print("2. GENERATING parser code...")
        # For V0.1, we use the hardcoded proven parser.
        # In later versions, this will be an LLM call.
        state['generated_code'] = PROVEN_ICICI_PARSER
        print("-> Using pre-defined parser for V0.1.")
        return state

    def test_node(self, state: AgentState) -> AgentState:
        print("3. TESTING the generated parser...")
        parser_path = Path("custom_parsers") / f"{state['target_bank']}_parser.py"
        parser_path.parent.mkdir(exist_ok=True)
        with open(parser_path, 'w', encoding='utf-8') as f:
            f.write(state["generated_code"])
        
        # Execute the test runner in a separate process for isolation
        test_process = subprocess.run(
            [sys.executable, "tests/test_runner.py", str(parser_path), state["pdf_path"], state["csv_path"]],
            capture_output=True, text=True
        )
        
        if test_process.returncode == 0:
            print("-> Test Passed!")
            state['test_results'] = {"success": True, "output": test_process.stdout}
        else:
            error_message = f"STDOUT:\\n{test_process.stdout}\\nSTDERR:\\n{test_process.stderr}"
            print("-> Test Failed.")
            state['test_results'] = {"success": False, "error": error_message}
            state['feedback'] = error_message
            
        return state

    def should_continue(self, state: AgentState) -> Literal["end", "retry"]:
        if state["test_results"]["success"]:
            return "end"
        else:
            # In V0.1, we fail immediately. Later, this will check attempts.
            return "end"

    def run(self, target_bank: str):
        print(f"Starting Agent Run for: {target_bank.upper()}")
        pdf_path = f"data/{target_bank}/icici sample.pdf"
        csv_path = f"data/{target_bank}/result.csv"
        
        if not all([Path(pdf_path).exists(), Path(csv_path).exists()]):
            print(f"Error: Ensure '{pdf_path}' and '{csv_path}' exist.")
            return

        initial_state = AgentState(
            target_bank=target_bank,
            pdf_path=pdf_path,
            csv_path=csv_path,
            plan={},
            generated_code="",
            test_results={},
            attempt=0,
            max_attempts=3,
            feedback="",
            status="starting"
        )
        
        final_state = self.graph.invoke(initial_state)
        
        print("\\n--- Agent Run Summary ---")
        if final_state['test_results'].get('success'):
            print(f"Success! Parser created at: custom_parsers/{target_bank}_parser.py")
        else:
            print("Failed. See logs for details.")
            print(final_state.get('feedback', 'No feedback available.'))

def main():
    parser = argparse.ArgumentParser(description="AI Agent for Bank Statement Parsers (V0.1)")
    parser.add_argument("--target", required=True, help="Target bank name (e.g., 'icici')")
    args = parser.parse_args()
    
    agent = CodeAgent()
    agent.run(args.target)

if __name__ == "__main__":
    main()