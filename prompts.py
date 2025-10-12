def get_code_generation_prompt(plan: dict, feedback: str = "") -> str:
    """
    Generates a V6 prompt that prioritizes a text-first, line-by-line parsing strategy.
    """
    
    csv_schema = plan.get('csv_schema', {})
    columns = csv_schema.get('columns', 'Not available')
    sample_rows = csv_schema.get('sample_rows', 'Not available')
    pdf_snippet = plan.get('pdf_text_snippet', 'Not available')

    if feedback:
        instruction = f"""
Your previous attempt failed with this error:
---
{feedback}
---
The error `The parser extracted 0 rows of data` means your code failed to extract any data. **Your previous strategy did not work.**
You MUST now adopt the **'Text-First Parsing Strategy'**. Read the PDF page by page, line by line, and use string splitting or regular expressions to identify and parse the transaction rows.
"""
    else:
        instruction = "Based on the context below, write the complete Python code for the parser. Use the 'Text-First Parsing Strategy' as it is the most reliable."

    prompt = f"""
You are an expert Python developer who writes production-ready code to parse complex PDF documents.

**Your Task:** Write a single, complete Python function `parse(pdf_path: str) -> pd.DataFrame`.

---
**Primary Method: Text-First Parsing Strategy**

This is the most reliable method for bank statements. Do not rely on `.extract_tables()` unless it is clearly a simple grid.
1.  Initialize an empty list to hold your transaction data (e.g., `all_transactions = []`).
2.  Loop through each `page` in `pdf.pages`.
3.  Get all the text from the page using `page.extract_text()`.
4.  Split the text into individual `lines` using `text.split('\\n')`.
5.  Loop through each `line` in `lines`.
6.  For each line, try to identify if it's a transaction. A transaction line usually starts with a date and contains numbers.
7.  If it's a transaction line, split the line into its components (Date, Narration, Debit, etc.). Be careful with lines that wrap around.
8.  Create a dictionary or list for the cleaned transaction and append it to `all_transactions`.
9.  After processing all pages, create the final DataFrame: `df = pd.DataFrame(all_transactions)`.

---
**Critical Requirements:**
1.  **Code Only:** Your output MUST BE ONLY raw Python code. Do not include explanations or markdown.
2.  **Complete Code:** The function must be fully implemented. No placeholders.
3.  **Dependencies:** Import `pdfplumber`, `pandas`, and `numpy as np`.
4.  **Data Cleaning**: Column headers must be stripped of whitespace. Numeric columns must be cleaned of commas and converted using `pd.to_numeric(..., errors='coerce')`.

---
**CONTEXT FOR THE PARSER**

**1. PDF Content Sample (for layout and headers):**
```text
{pdf_snippet}
2. Required CSV Schema (The final structure):

Columns: {columns}

Sample Data:

{sample_rows}
Instruction:
{instruction}

Now, provide the complete, clean Python code using the Text-First strategy.
"""
    return prompt