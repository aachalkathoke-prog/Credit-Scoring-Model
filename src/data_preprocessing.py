import pandas as pd

df = pd.read_csv("data/raw/credit_data.csv")

print(df.head())

df.dropna(inplace=True)

df.to_csv("data/processed/cleaned_data.csv", index=False)

print("Data cleaned successfully")