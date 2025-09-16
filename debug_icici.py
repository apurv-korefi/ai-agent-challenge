import pandas as pd
from custom_parsers import icici_parser

pdf = "data/icici/icici_sample.pdf"
csv = "data/icici/icici_sample.csv"

out = icici_parser.parse(pdf)
expected = pd.read_csv(csv)

print("EXPECTED\n", expected.head(10))
print("GOT\n", out.head(10))
print("\nRows:", len(expected), len(out))
