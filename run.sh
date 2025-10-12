#!/bin/bash

# This script runs the full workflow:
# 1. Runs the AI agent to create a parser for a specific bank.
# 2. If successful, it uses the new parser to generate the final result.csv.
#
# This script does NOT use a virtual environment or API keys.
# It assumes Python and the required packages are installed in your system.
#
# Usage: ./generate_results.sh <bank_name>
# Example: ./generate_results.sh bob

# --- Configuration ---
set -e # Exit immediately if a command fails
TARGET_BANK=$1

# --- Validation ---
if [ -z "$TARGET_BANK" ]; then
    echo "❌ Error: No target bank specified."
    echo "Usage: ./generate_results.sh <bank_name>"
    exit 1
fi

echo "================================================="
echo " STEP 1: RUNNING AGENT TO CREATE PARSER"
echo "================================================="
python agent.py --target "$TARGET_BANK"

# --- Check if the parser was created successfully ---
PARSER_FILE="custom_parsers/${TARGET_BANK}_parser.py"
if [ ! -f "$PARSER_FILE" ]; then
    echo "❌ Error: Agent failed to create the parser at '$PARSER_FILE'."
    exit 1
fi

echo ""
echo "================================================="
echo " STEP 2: GENERATING FINAL result.csv"
echo "================================================="
PDF_FILE=$(find "data/$TARGET_BANK" -name "*.pdf" -print -quit)

if [ -z "$PDF_FILE" ]; then
    echo "❌ Error: Could not find a PDF file in 'data/$TARGET_BANK' to process."
    exit 1
fi

python run_parser.py --bank "$TARGET_BANK" --input "$PDF_FILE" --output "result.csv"

echo ""
echo "✅ Workflow complete! 'result.csv' has been generated."   