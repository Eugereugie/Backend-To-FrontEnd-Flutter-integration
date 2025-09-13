import pandas as pd
from collections import Counter

# Load the dataset
csv_path = "Crop_recommendation.csv"
df = pd.read_csv(csv_path)

# Remove duplicate rows
df = df.drop_duplicates()

# Remove obvious outliers (optional, can be customized)
for col in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']:
    df = df[(df[col] >= df[col].quantile(0.01)) & (df[col] <= df[col].quantile(0.99))]

# Balance the dataset by downsampling majority classes
min_count = Counter(df['label']).most_common()[-1][1]
balanced_df = df.groupby('label').apply(lambda x: x.sample(min_count, random_state=42)).reset_index(drop=True)

# Shuffle the dataset
balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save cleaned and balanced data
balanced_df.to_csv("Crop_recommendation_cleaned.csv", index=False)

print("Cleaned and balanced dataset saved as Crop_recommendation_cleaned.csv")
