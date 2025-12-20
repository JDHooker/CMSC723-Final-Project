import pandas as pd
import seaborn as sns

import matplotlib.pyplot as plt

# Load the data
df = pd.read_csv('merged_table.csv')

# Basic statistics
print("Gender Distribution:")
print(df['gender'].value_counts())
print("\nGender Proportions:")
print(df['gender'].value_counts(normalize=True))
print("\nMissing Values:")
print(df['gender'].isna().sum())
