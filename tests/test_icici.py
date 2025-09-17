# tests/test_icici.py
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from custom_parsers import icici_parser

def test_icici_parser():
    expected = pd.read_csv("data/icici/icici_sample.csv")
    got = icici_parser.parse("data/icici/icici sample.pdf")
    assert got.equals(expected)
