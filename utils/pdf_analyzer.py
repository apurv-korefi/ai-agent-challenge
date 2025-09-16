"""PDF Analysis utilities for bank statement parsing."""

import pdfplumber
from typing import Dict, List, Any
from pathlib import Path

def analyze_pdf_structure(pdf_path: Path) -> Dict[str, Any]:
    """Comprehensive PDF structure analysis."""
    with pdfplumber.open(pdf_path) as pdf:
        analysis = {
            "total_pages": len(pdf.pages),
            "pages": [],
            "common_patterns": [],
            "potential_tables": []
        }
        
        for i, page in enumerate(pdf.pages):
            page_analysis = analyze_page(page, i)
            analysis["pages"].append(page_analysis)
        
        return analysis

def analyze_page(page, page_num: int) -> Dict[str, Any]:
    """Analyze individual page structure."""
    text = page.extract_text()
    tables = page.extract_tables()
    
    return {
        "page_number": page_num + 1,
        "text_length": len(text) if text else 0,
        "line_count": len(text.split('\n')) if text else 0,
        "tables_found": len(tables),
        "has_structured_data": len(tables) > 0,
        "sample_lines": text.split('\n')[:10] if text else []
    }
