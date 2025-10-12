import argparse
import getpass
import os
import subprocess
import sys
from pathlib import Path
from typing import TypedDict, Literal

import fitz  # PyMuPDF
import pandas as pd
import pdfplumber
from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, StateGraph

from prompts import get_code_generation_prompt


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
    pdf_password: str


class CodeAgent:
    """An autonomous agent that generates and refines PDF parsers."""

    def __init__(self):
        load_dotenv()
        self.graph = self._build_graph()
        self.client = None  # Lazily initialize the API client

    def _initialize_client(self):
        """Initializes the Groq client if it hasn't been already."""
        if self.client is None:
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY not found in environment variables.")
            self.client = Groq(api_key=api_key)

    def _build_graph(self) -> StateGraph:
        """Builds the LangGraph workflow for the agent."""
        builder = StateGraph(AgentState)
        builder.add_node("analyze", self.analyze_node)
        builder.add_node("generate", self.generate_node)
        builder.add_node("test", self.test_node)
        builder.add_node("refine", self.refine_node)
        builder.set_entry_point("analyze")
        builder.add_edge("analyze", "generate")
        builder.add_edge("generate", "test")
        builder.add_conditional_edges(
            "test",
            self._should_continue,
            {"end": END, "retry": "refine"}
        )
        builder.add_edge("refine", "generate")
        return builder.compile()

    def analyze_node(self, state: AgentState) -> AgentState:
        """Analyzes the source PDF and CSV to create a plan."""
        print("1. ANALYZING source files...")
        password = None
        try:
            # Analyze CSV for schema
            df = pd.read_csv(state["csv_path"])
            plan = {
                "target_bank": state["target_bank"],
                "csv_schema": {"columns": df.columns.tolist(), "sample_rows": df.head(3).to_string()}
            }

            # Analyze PDF for layout, handling passwords
            print("-> Analyzing PDF layout...")
            doc = fitz.open(state["pdf_path"])
            if doc.is_encrypted:
                print("-> This PDF is password protected.")
                password = getpass.getpass("Please enter the PDF password: ")
                if not doc.authenticate(password):
                    print("-> Incorrect password. Halting.")
                    return {**state, "feedback": "Incorrect PDF password provided.", "status": "failed"}
                print("-> Password accepted.")

            with pdfplumber.open(state["pdf_path"], password=password) as pdf:
                if not pdf.pages:
                    raise FileNotFoundError("PDF is empty or could not be read.")
                plan["pdf_text_snippet"] = pdf.pages[0].extract_text()[:1500]

            print(f"-> Analysis complete. Target columns: {plan['csv_schema']['columns']}")
            return {**state, "plan": plan, "attempt": 0, "pdf_password": password or ""}

        except Exception as e:
            print(f"-> Analysis failed: {e}")
            return {**state, "feedback": f"Failed to analyze files: {e}", "status": "failed"}

    def generate_node(self, state: AgentState) -> AgentState:
        """Generates parser code using the LLM."""
        if state.get("status") == "failed":
            return state
        print(f"\n2. GENERATING parser code (Attempt {state['attempt'] + 1}/{state['max_attempts']})...")
        
        try:
            self._initialize_client()
            prompt = get_code_generation_prompt(state['plan'], state.get('feedback', ''))
            
            response = self.client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            generated_code = response.choices[0].message.content.strip()
            # Clean up markdown code fences
            if generated_code.startswith("```python"):
                generated_code = generated_code[len("```python"):].strip()
            if generated_code.endswith("```"):
                generated_code = generated_code[:-3].strip()

            print("-> Code generation successful.")
            return {**state, 'generated_code': generated_code}

        except Exception as e:
            print(f"-> Code generation failed: {e}")
            return {**state, 'feedback': f"The API call failed with error: {e}."}

    def test_node(self, state: AgentState) -> AgentState:
        """Writes the generated code to a file and tests it."""
        if state.get("status") == "failed" or not state.get("generated_code"):
            error_msg = state.get("feedback", "No code was generated.")
            print(f"-> Skipping test: {error_msg}")
            return {**state, 'test_results': {"success": False, "error": error_msg}}

        print("3. TESTING the generated parser...")
        parser_path = Path("custom_parsers") / f"{state['target_bank']}_parser.py"
        parser_path.parent.mkdir(exist_ok=True)
        parser_path.write_text(state["generated_code"], encoding='utf-8')

        cmd = [
            sys.executable, "tests/test_runner.py",
            str(parser_path), state["pdf_path"], state["csv_path"],
            state.get("pdf_password", "")
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')
        
        if result.returncode == 0:
            print("-> Test Passed!")
            return {**state, 'test_results': {"success": True, "output": result.stdout}}
        else:
            error_message = f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
            print("-> Test Failed.")
            return {**state, 'test_results': {"success": False, "error": error_message}}

    def refine_node(self, state: AgentState) -> AgentState:
        """Prepares the feedback for the next generation attempt."""
        print("4. REFINING based on test failure...")
        error_details = state["test_results"].get("error", "An unknown error occurred.")
        return {**state, "feedback": error_details, "attempt": state["attempt"] + 1}

    def _should_continue(self, state: AgentState) -> Literal["end", "retry"]:
        """Determines whether to continue the loop or end."""
        if state.get("status") == "failed":
            return "end"
        if state["test_results"].get("success"):
            return "end"
        if state["attempt"] >= state["max_attempts"] - 1:
            print(f"\n-> Maximum attempts ({state['max_attempts']}) reached. Ending run.")
            return "end"
        return "retry"

    def run(self, target_bank: str):
        """Executes the full agent workflow."""
        print(f"🚀 Starting Autonomous Agent Run for: {target_bank.upper()}")
        
        data_dir = Path("data") / target_bank
        if not data_dir.is_dir():
            print(f"Error: Target directory not found at '{data_dir}'")
            return

        try:
            pdf_path = next(data_dir.glob("*.pdf"))
            csv_path = next(data_dir.glob("*_sample.csv"))
        except StopIteration:
            print(f"Error: Missing required files in '{data_dir}'.")
            print("Ensure a PDF file and a '*_sample.csv' file are present.")
            return
        
        print(f"-> Found PDF: {pdf_path.name}")
        print(f"-> Found Ground Truth CSV: {csv_path.name}")

        initial_state = AgentState(
            target_bank=target_bank,
            pdf_path=str(pdf_path),
            csv_path=str(csv_path),
            plan={}, generated_code="", test_results={}, attempt=0, max_attempts=3,
            feedback="", status="starting", pdf_password=""
        )
        
        final_state = self.graph.invoke(initial_state)
        
        print("\n--- Agent Run Summary ---")
        if final_state.get('test_results', {}).get('success'):
            print(f"Success! Parser created at: custom_parsers/{target_bank}_parser.py")
        else:
            print("Failed. The agent could not create a working parser.")
            print("\n--- Final Status Log ---")
            print(final_state.get('feedback', 'No feedback available.'))

def main():
    """Main entry point for the agent's command-line interface."""
    parser = argparse.ArgumentParser(
        description="An AI agent that autonomously writes parsers for bank statement PDFs.",
        epilog="Example: python agent.py --target icici"
    )
    parser.add_argument(
        "--target",
        required=True,
        help="The sub-directory in 'data' containing the sample PDF and CSV (e.g., 'icici', 'bob')."
    )
    args = parser.parse_args()
    
    agent = CodeAgent()
    agent.run(args.target)

if __name__ == "__main__":
    main()