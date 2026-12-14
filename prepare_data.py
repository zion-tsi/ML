"""Create balanced_data.csv using the same undersampling approach as the source notebook."""
import argparse
import pandas as pd

EXPECTED = [
    "sex", "age", "jaundice", "abdomenal swelling", "abdomenal pain",
    "vomiting", "weight loss", "pruritus", "oedema", "muscle/joint ache",
    "HBsAg"
]

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="mame_csv.csv")
args = parser.parse_args()

df = pd.read_csv(args.data)
missing = [c for c in EXPECTED if c not in df.columns]
if missing:
    raise ValueError("Missing required columns: " + ", ".join(missing))

df = df[EXPECTED].copy()
df["HBsAg"] = pd.to_numeric(df["HBsAg"], errors="coerce")
df = df.dropna(subset=["HBsAg"])
df = df[df["HBsAg"].isin([0, 1])]

# Preserve the original notebook's class-balancing strategy.
positive = df[df["HBsAg"] == 1]
negative = df[df["HBsAg"] == 0]
n = min(len(positive), len(negative))
if n == 0:
    raise ValueError("Both HBsAg classes (0 and 1) must be present.")
balanced = pd.concat([
    positive.sample(n=n, random_state=42),
    negative.sample(n=n, random_state=42)
]).sample(frac=1, random_state=42).reset_index(drop=True)

balanced.to_csv("balanced_data.csv", index=False)
print(f"Saved balanced_data.csv with {len(balanced)} rows.")
print(balanced["HBsAg"].value_counts().sort_index())
