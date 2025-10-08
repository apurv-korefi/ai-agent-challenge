# custom_parsers/icici_parser.py

def parse_icici_pdf(pdf_path):
    """
    Example parser function for ICICI bank PDF statements.
    Parses the given PDF and extracts relevant transaction data.

    Parameters:
    pdf_path (str): Path to the ICICI bank statement PDF.

    Returns:
    dict: Parsed structured data such as transactions and summary.
    """
    print(f"Parsing ICICI bank PDF at: {pdf_path}")

    # TODO: Implement actual PDF parsing logic or call AI model here
    # Example placeholder returned data
    parsed_data = {
        "transactions": [
            {"date": "2025-09-01", "description": "Payment", "amount": -5000},
            {"date": "2025-09-05", "description": "Salary", "amount": 75000},
        ],
        "summary": {
            "opening_balance": 10000,
            "closing_balance": 80000,
        },
    }

    return parsed_data
