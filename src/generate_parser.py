from google import genai
import os

def init_genai_client(api_key: str = None):
    if api_key:
        return genai.Client(api_key=api_key)
    return genai.Client()

def generate_code(client, bank_name: str, sample_pdf_path: str, sample_csv_path: str) -> str:
    prompt = f"""
You are an expert software developer creating a bank statement PDF parser for {bank_name}.
Write a Python function def parse(pdf_path: str) -> pd.DataFrame that parses the PDF
and returns a DataFrame matching the CSV layout at {sample_csv_path}.
Return only the Python code for this function along with necessary imports.
"""
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    return response.text
