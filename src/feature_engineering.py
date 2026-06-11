import pandas as pd

df = pd.read_csv("data/processed/cleaned_data.csv")

df["Debt_Income_Ratio"] = df["Debt"] / df["Income"]

df.to_csv("data/processed/cleaned_data.csv", index=False)

print("Feature engineering completed")