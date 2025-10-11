# prompts.py

def get_code_generation_prompt(plan: dict, feedback: str = "") -> str:
    """
    Generates a very strict and example-driven prompt for the LLM.
    """
    
    csv_schema = plan.get('csv_schema', {})
    columns = csv_schema.get('columns', 'Not available')
    sample_rows = csv_schema.get('sample_rows', 'Not available')

    if feedback:
        instruction = f"""
Your previous attempt failed. Here is the error feedback from the test run:
---
{feedback}
---
Analyze the error and rewrite the entire Python parser function to fix the issue. **Refer to the 'Best Practices' section for the correct way to clean numeric data.**
"""
    else:
        instruction = "Based on the context and best practices below, write the complete Python code for the parser."

    prompt = f"""
You are an expert Python developer who writes clean, production-ready code.

**Your Task:**
Write a single Python function `parse(pdf_path: str) -> pd.DataFrame`.

**Critical Requirements & Rules:**
1.  **Code Only:** Your output MUST BE ONLY raw Python code. Do not include any explanations, comments, or markdown.
2.  **No Placeholders:** The generated code must be complete and functional.
3.  **Dependencies:** You must import `pdfplumber`, `pandas`, and `numpy as np`.
4.  **Multi-Page Logic:** The code must iterate through ALL pages of the PDF and combine transaction data.

**Best Practices & Examples:**
-   **Data Cleaning:** The most common source of errors is converting text to numbers. **Do not check for commas in a loop.** The best and safest way to handle numeric columns is to use `pd.to_numeric` with `errors='coerce'`. This automatically handles commas, spaces, and empty cells.
-   **Correct Code Example for Cleaning Columns:**
    ```python
    # This is the correct way to clean the numeric columns
    for col in ['Debit Amt', 'Credit Amt', 'Balance']:
        if col in df.columns:
            # First, ensure the column is of string type to use .str accessor
            df[col] = df[col].astype(str).str.replace(',', '', regex=False)
            # Now, convert to numeric, turning errors into NaN
            df[col] = pd.to_numeric(df[col], errors='coerce')
    ```

**Context for the Parser:**
-   **Target Bank:** {plan.get('target_bank', 'Unknown')}
-   **Required CSV Columns:** The final DataFrame MUST have these columns in this exact order: `{columns}`.
-   **Sample CSV Data:**
    ```
    {sample_rows}
    ```

**Instruction:**
{instruction}

Now, provide the complete, clean Python code.
"""
    return prompt