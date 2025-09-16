"""
Agent-as-Coder: Automated Bank Statement Parser Generator

This agent analyzes bank statement PDFs and generates custom parsers automatically.
It uses a plan-code-test-refine loop to create working parsers.
"""

import os
import sys
import argparse
import subprocess
import pandas as pd
from typing import Optional, Dict, Any, List
from pathlib import Path
import re
import json

# LLM imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage, SystemMessage
from dotenv import load_dotenv

# PDF processing
import PyPDF2

class BankStatementAgent:
    """Agent that generates custom bank statement parsers"""
    
    def __init__(self, model_name: str = "gemini-pro"):
        load_dotenv()
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.1
        )
        self.max_attempts = 3
        
    def extract_pdf_text(self, pdf_path: str) -> str:
        """Extract text content from PDF"""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            return f"Error reading PDF: {str(e)}"
    
    def analyze_statement_structure(self, pdf_text: str, csv_data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze the PDF structure and CSV schema"""
        analysis_prompt = f"""
        Analyze this bank statement PDF text and the expected CSV schema:
        
        PDF Content (first 1000 chars):
        {pdf_text[:1000]}
        
        Expected CSV Schema:
        Columns: {list(csv_data.columns)}
        Sample data:
        {csv_data.head().to_string()}
        
        Return a JSON analysis with:
        1. bank_name: detected bank name
        2. date_pattern: regex pattern for dates
        3. transaction_pattern: how transactions are structured
        4. amount_pattern: how amounts are formatted
        5. parsing_strategy: step-by-step extraction approach
        """
        
        response = self.llm.invoke([HumanMessage(content=analysis_prompt)])
        return {"analysis": response.content, "pdf_sample": pdf_text[:500]}
    
    def generate_parser_code(self, bank: str, analysis: Dict[str, Any], csv_schema: List[str]) -> str:
        """Generate the parser code based on analysis"""
        
        code_prompt = f"""
        Create a Python parser for {bank.upper()} bank statements.
        
        Analysis: {analysis['analysis']}
        
        Required function signature:
        ```python
        def parse(pdf_path: str) -> pd.DataFrame:
            # Your implementation here
            pass
        ```
        
        Requirements:
        1. Return DataFrame with columns: {csv_schema}
        2. The format has Date, Description, Debit Amt, Credit Amt, Balance columns
        3. Debit and Credit amounts can be empty strings when not applicable
        4. Parse dates in DD-MM-YYYY format
        5. Handle numeric amounts properly (some have decimals)
        6. Include error handling
        7. Use pandas and PyPDF2 libraries
        8. Make it robust for similar bank statement formats
        
        Sample PDF content to work with:
        {analysis['pdf_sample']}
        
        The PDF contains tabular data with transactions. Extract each line and parse into the required columns.
        Generate complete, working Python code with imports.
        """
        
        response = self.llm.invoke([HumanMessage(content=code_prompt)])
        return self.extract_code_from_response(response.content)
    
    def extract_code_from_response(self, response: str) -> str:
        """Extract Python code from LLM response"""
        # Find code blocks
        code_pattern = r'```python(.*?)```'
        matches = re.findall(code_pattern, response, re.DOTALL)
        
        if matches:
            return matches[0].strip()
        
        # Fallback: return the whole response
        return response
    
    def save_parser(self, bank: str, code: str) -> str:
        """Save the generated parser to file"""
        parser_path = f"custom_parsers/{bank}_parser.py"
        
        # Ensure imports are included
        if "import" not in code[:100]:
            imports = """import pandas as pd
import PyPDF2
import re
from typing import Optional
from datetime import datetime

"""
            code = imports + code
        
        os.makedirs("custom_parsers", exist_ok=True)
        
        with open(parser_path, 'w') as f:
            f.write(code)
        
        return parser_path
    
    def test_parser(self, parser_path: str, pdf_path: str, expected_csv: str) -> Dict[str, Any]:
        """Test the generated parser"""
        try:
            # Import the parser dynamically
            spec = __import__(parser_path.replace('.py', '').replace('/', '.'))
            parser_module = getattr(spec, parser_path.split('/')[-1].replace('.py', ''))
            
            # Run the parser
            result_df = parser_module.parse(pdf_path)
            
            # Load expected results
            expected_df = pd.read_csv(expected_csv)
            
            # Compare results
            success = result_df.equals(expected_df)
            
            return {
                "success": success,
                "result_shape": result_df.shape,
                "expected_shape": expected_df.shape,
                "columns_match": list(result_df.columns) == list(expected_df.columns),
                "error": None
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "result_shape": None,
                "expected_shape": None,
                "columns_match": False
            }
    
    def refine_parser(self, parser_code: str, test_result: Dict[str, Any], analysis: Dict[str, Any]) -> str:
        """Refine the parser based on test results"""
        
        refine_prompt = f"""
        The parser failed testing. Please fix the issues:
        
        Current parser code:
        ```python
        {parser_code}
        ```
        
        Test result: {test_result}
        Original analysis: {analysis['analysis']}
        
        Fix the parser to handle the specific format correctly.
        Return the corrected complete code.
        """
        
        response = self.llm.invoke([HumanMessage(content=refine_prompt)])
        return self.extract_code_from_response(response.content)
    
    def run(self, target_bank: str) -> bool:
        """Main agent execution loop"""
        print(f"🤖 Starting Agent-as-Coder for {target_bank.upper()} bank...")
        
        # Paths
        pdf_path = f"data/{target_bank}/{target_bank}_sample.pdf"
        csv_path = f"data/{target_bank}/{target_bank}_sample.csv"
        
        # Check input files
        if not os.path.exists(pdf_path) or not os.path.exists(csv_path):
            print(f"❌ Missing input files: {pdf_path} or {csv_path}")
            return False
        
        # Load data
        pdf_text = self.extract_pdf_text(pdf_path)
        csv_data = pd.read_csv(csv_path)
        
        print("📄 Analyzing statement structure...")
        analysis = self.analyze_statement_structure(pdf_text, csv_data)
        
        # Agent loop: plan → code → test → refine
        for attempt in range(self.max_attempts):
            print(f"🔄 Attempt {attempt + 1}/{self.max_attempts}")
            
            # Generate parser code
            print("💻 Generating parser code...")
            parser_code = self.generate_parser_code(target_bank, analysis, list(csv_data.columns))
            
            # Save parser
            parser_path = self.save_parser(target_bank, parser_code)
            print(f"💾 Saved parser: {parser_path}")
            
            # Test parser
            print("🧪 Testing parser...")
            test_result = self.test_parser(parser_path, pdf_path, csv_path)
            
            if test_result["success"]:
                print("✅ Parser generated successfully!")
                return True
            
            print(f"❌ Test failed: {test_result['error']}")
            
            if attempt < self.max_attempts - 1:
                print("🔧 Refining parser...")
                parser_code = self.refine_parser(parser_code, test_result, analysis)
        
        print("❌ Failed to generate working parser after all attempts")
        return False


def main():
    """CLI entry point"""
    parser = argparse.ArgumentParser(description="Agent-as-Coder: Generate bank statement parsers")
    parser.add_argument("--target", required=True, help="Target bank name (e.g., icici, sbi)")
    
    args = parser.parse_args()
    
    # Initialize and run agent
    agent = BankStatementAgent()
    success = agent.run(args.target)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
