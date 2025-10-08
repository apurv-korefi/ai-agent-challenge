# tests/test_agent.py
import unittest
from src.agent import run_agent

class TestAgent(unittest.TestCase):
    def test_run_agent(self):
        # Here, just test the function runs without error
        run_agent("icici")

if __name__ == '__main__':
    unittest.main()
