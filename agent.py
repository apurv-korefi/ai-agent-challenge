#!/usr/bin/env python3
"""
Agent-as-Coder: Autonomous PDF Parser Generator
Develops custom parsers for bank statement PDFs using AI agents.
"""

import os
import sys
import argparse
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional
from langgraph.graph import Graph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage
import pdfplumber
import json
import subprocess

class PDFParserAgent:
    def __init__(self, target_bank: str, max_attempts: int = 3):
        self.target_bank = target_bank.lower()
        self.max_attempts = max_attempts
        self.attempt_count = 0
        self.project_root = Path(__file__).parent
        self.data_dir = self.project_root / "data" / self.target_bank
        self.parser_dir = self.project_root / "custom_parsers"
        self.parser_file = self.parser_dir / f"{self.target_bank}_parser.py"
        
        # Initialize LLM
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-pro",
            temperature=0.1,
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
        
        # Create directories
        self.parser_dir.mkdir(exist_ok=True)
        
    def analyze_pdf(self, pdf_path: Path) -> Dict[str, Any]:
        """Analyze PDF structure and extract sample content."""
        analysis = {
            "pages": [],
            "structure": {},
            "sample_text": ""
        }
        
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                tables = page.extract_tables()
                
                page_info = {
                    "page_num": i + 1,
                    "text_length": len(text) if text else 0,
                    "has_tables": len(tables) > 0,
                    "table_count": len(tables),
                    "sample_text": text[:500] if text else ""
                }
                analysis["pages"].append(page_info)
                
                # Keep first page text as sample
                if i == 0:
                    analysis["sample_text"] = text[:1000] if text else ""
                    
        return analysis
    
    def load_expected_output(self) -> pd.DataFrame:
        """Load expected CSV output for comparison."""
        csv_files = list(self.data_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV file found in {self.data_dir}")
        return pd.read_csv(csv_files[0])
    
    def generate_parser_code(self, pdf_analysis: Dict, expected_df: pd.DataFrame) -> str:
        """Generate parser code using LLM."""
        expected_columns = list(expected_df.columns)
        sample_data = expected_df.head(3).to_dict('records')
        
        prompt = f"""
Create a Python parser for {self.target_bank.upper()} bank PDF statements.

PDF Analysis:
- Total pages: {len(pdf_analysis['pages'])}
- Sample text from first page:
{pdf_analysis['sample_text']}

Expected Output Schema:
Columns: {expected_columns}
Sample data: {json.dumps(sample_data, indent=2)}

Requirements:
1. Create a function `parse(pdf_path: str) -> pd.DataFrame`
2. Use pdfplumber for PDF extraction
3. Return DataFrame with exact columns: {expected_columns}
4. Handle errors gracefully
5. Add proper type hints and docstrings

Generate complete Python code for the parser:
"""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        return self.extract_python_code(response.content)
    
    def extract_python_code(self, llm_response: str) -> str:
        """Extract Python code from LLM response."""
        import re
        
        # Look for code blocks
        code_blocks = re.findall(r'```python\n(.*?)\n```', llm_response, re.DOTALL)
        if code_blocks:
            return code_blocks[0]
        
        # If no code blocks, try to extract everything that looks like Python
        lines = llm_response.split('\n')
        code_lines = []
        in_code = False
        
        for line in lines:
            if 'import' in line or 'def ' in line or 'class ' in line:
                in_code = True
            if in_code:
                code_lines.append(line)
        
        return '\n'.join(code_lines)
    
    def write_parser_file(self, code: str) -> None:
        """Write parser code to file."""
        header = f'''"""
Custom PDF Parser for {self.target_bank.upper()} Bank Statements
Generated automatically by Agent-as-Coder
"""

import pandas as pd
import pdfplumber
from typing import List, Dict, Any
from pathlib import Path

'''
        
        full_code = header + code
        
        with open(self.parser_file, 'w') as f:
            f.write(full_code)
    
    def test_parser(self) -> tuple[bool, str]:
        """Test the generated parser."""
        try:
            # Import the parser
            sys.path.insert(0, str(self.parser_dir))
            parser_module = __import__(f"{self.target_bank}_parser")
            
            # Find PDF file
            pdf_files = list(self.data_dir.glob("*.pdf"))
            if not pdf_files:
                return False, "No PDF file found for testing"
            
            # Run parser
            result_df = parser_module.parse(str(pdf_files[0]))
            expected_df = self.load_expected_output()
            
            # Compare results
            if self.compare_dataframes(result_df, expected_df):
                return True, "Parser test passed!"
            else:
                return False, f"Output mismatch. Expected: {expected_df.shape}, Got: {result_df.shape}"
                
        except Exception as e:
            return False, f"Parser test failed: {str(e)}"
    
    def compare_dataframes(self, df1: pd.DataFrame, df2: pd.DataFrame) -> bool:
        """Compare two dataframes for structural similarity."""
        try:
            # Check columns
            if set(df1.columns) != set(df2.columns):
                return False
            
            # Check shape similarity (allow some variance)
            if abs(len(df1) - len(df2)) > 2:
                return False
            
            return True
        except:
            return False
    
    def refine_parser(self, error_msg: str, current_code: str) -> str:
        """Refine parser code based on error feedback."""
        expected_df = self.load_expected_output()
        expected_columns = list(expected_df.columns)
        
        prompt = f"""
The previous parser code failed with error: {error_msg}

Current code:
{current_code}

Expected output columns: {expected_columns}
Sample expected data: {expected_df.head(2).to_dict('records')}

Please fix the code to handle this error and ensure it returns a DataFrame with the correct structure.
Focus on:
1. Robust PDF text extraction
2. Proper data cleaning and parsing
3. Correct column names and types
4. Error handling

Provide the complete corrected Python code:
"""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        return self.extract_python_code(response.content)

# LangGraph State and Nodes
class AgentState:
    def __init__(self):
        self.pdf_analysis: Optional[Dict] = None
        self.expected_df: Optional[pd.DataFrame] = None
        self.parser_code: Optional[str] = None
        self.test_result: Optional[tuple] = None
        self.attempt_count: int = 0
        self.max_attempts: int = 3
        self.success: bool = False

def plan_node(state: AgentState, agent: PDFParserAgent) -> AgentState:
    """Planning phase - analyze PDF and load expected output."""
    print("🔍 Planning: Analyzing PDF and expected output...")
    
    # Find PDF file
    pdf_files = list(agent.data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF file found in {agent.data_dir}")
    
    state.pdf_analysis = agent.analyze_pdf(pdf_files[0])
    state.expected_df = agent.load_expected_output()
    
    print(f"✅ Analysis complete: {len(state.pdf_analysis['pages'])} pages, {len(state.expected_df.columns)} columns expected")
    return state

def generate_node(state: AgentState, agent: PDFParserAgent) -> AgentState:
    """Code generation phase."""
    print(f"🤖 Generating parser code (attempt {state.attempt_count + 1})...")
    
    if state.attempt_count == 0:
        # First attempt - generate from scratch
        state.parser_code = agent.generate_parser_code(state.pdf_analysis, state.expected_df)
    else:
        # Refinement attempt
        error_msg = state.test_result[1] if state.test_result else "Unknown error"
        state.parser_code = agent.refine_parser(error_msg, state.parser_code)
    
    agent.write_parser_file(state.parser_code)
    print("✅ Parser code generated and saved")
    return state

def test_node(state: AgentState, agent: PDFParserAgent) -> AgentState:
    """Testing phase."""
    print("🧪 Testing generated parser...")
    
    state.test_result = agent.test_parser()
    state.attempt_count += 1
    
    if state.test_result[0]:
        state.success = True
        print("✅ Parser test passed!")
    else:
        print(f"❌ Test failed: {state.test_result[1]}")
    
    return state

def should_retry(state: AgentState) -> str:
    """Decide whether to retry or finish."""
    if state.success:
        return "finish"
    elif state.attempt_count >= state.max_attempts:
        print(f"❌ Max attempts ({state.max_attempts}) reached")
        return "finish"
    else:
        print(f"🔄 Retrying... (attempt {state.attempt_count + 1}/{state.max_attempts})")
        return "retry"

def create_agent_graph() -> Graph:
    """Create the agent execution graph."""
    graph = Graph()
    
    graph.add_node("plan", lambda state, agent: plan_node(state, agent))
    graph.add_node("generate", lambda state, agent: generate_node(state, agent))
    graph.add_node("test", lambda state, agent: test_node(state, agent))
    
    # Define flow
    graph.add_edge("plan", "generate")
    graph.add_edge("generate", "test")
    graph.add_conditional_edges(
        "test",
        should_retry,
        {
            "retry": "generate",
            "finish": END
        }
    )
    
    graph.set_entry_point("plan")
    return graph

def main():
    parser = argparse.ArgumentParser(description="AI Agent for generating PDF parsers")
    parser.add_argument("--target", required=True, help="Target bank name (e.g., icici)")
    parser.add_argument("--max-attempts", type=int, default=3, help="Maximum retry attempts")
    
    args = parser.parse_args()
    
    print(f"🚀 Starting Agent-as-Coder for {args.target.upper()} bank parser...")
    
    # Initialize agent
    agent = PDFParserAgent(args.target, args.max_attempts)
    
    # Create and run graph
    graph = create_agent_graph()
    state = AgentState()
    state.max_attempts = args.max_attempts
    
    # Execute agent workflow
    try:
        # Run the graph with agent context
        current_node = "plan"
        while current_node != END:
            if current_node == "plan":
                state = plan_node(state, agent)
                current_node = "generate"
            elif current_node == "generate":
                state = generate_node(state, agent)
                current_node = "test"
            elif current_node == "test":
                state = test_node(state, agent)
                current_node = should_retry(state)
                if current_node == "retry":
                    current_node = "generate"
                elif current_node == "finish":
                    current_node = END
        
        if state.success:
            print(f"🎉 Success! Parser created at: {agent.parser_file}")
            print(f"📊 Run tests with: pytest tests/test_parsers.py -k {args.target}")
        else:
            print("❌ Failed to create working parser after maximum attempts")
            sys.exit(1)
            
    except Exception as e:
        print(f"💥 Agent execution failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
