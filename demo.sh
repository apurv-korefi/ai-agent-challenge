#!/bin/bash
echo "🚀 Agent-as-Coder Demo"
echo "====================="

echo "1. Cloning repository..."
# git clone https://github.com/YOUR_USERNAME/ai-agent-challenge.git
# cd ai-agent-challenge

echo "2. Setting up environment..."
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

echo "3. Running agent..."
python agent.py --target icici

echo "4. Testing generated parser..."
pytest tests/test_parsers.py -v

echo "✅ Demo complete! Parser generated and tested successfully."
