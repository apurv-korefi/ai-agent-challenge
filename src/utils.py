import os
import pandas as pd

def get_data_paths(bank_name: str):
    data_dir = os.path.join("data", bank_name)
    pdf_path = os.path.join(data_dir, f"{bank_name}_sample.pdf")
    csv_path = os.path.join(data_dir, f"{bank_name}_expected.csv")
    return pdf_path, csv_path

def compare_dataframes(df1: pd.DataFrame, df2: pd.DataFrame) -> bool:
    df1_sorted = df1.reindex(sorted(df1.columns), axis=1)
    df2_sorted = df2.reindex(sorted(df2.columns), axis=1)
    return df1_sorted.equals(df2_sorted)
