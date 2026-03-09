import pandas as pd

df = pd.read_csv("../data/creditcard.csv")

print("Dataset loaded successfully")
print("Number of rows:", df.shape[0])
print("Number of features:", df.shape[1])

print("\nTarget column distribution:")
print(df["Class"].value_counts())

print("\nClass imbalance (%):")
print(df["Class"].value_counts(normalize=True) * 100)
