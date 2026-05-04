import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('deceptive-opinion.csv')

print("Dataset Analysis:")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nDeceptive distribution:")
print(df["deceptive"].value_counts())
print("\nHotel distribution:")
print(df["hotel"].value_counts())
print("\nPolarity distribution:")
print(df["polarity"].value_counts())
print("\nSource distribution:")
print(df["source"].value_counts())

# Sample reviews
print("\nSample truthful reviews:")
print(df[df["deceptive"] == "truthful"]["text"].head(2).values)

print("\nSample deceptive reviews:")
print(df[df["deceptive"] == "deceptive"]["text"].head(2).values)
