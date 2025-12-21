import pandas as pd

import matplotlib.pyplot as plt

# Load the data
df = pd.read_csv('merged_table.csv')

# Data analysis of sentiment attribute
print("Sentiment Analysis")
print("=" * 50)
print(f"Total records: {len(df)}")

# Get top 5 values with frequency and percentage
sentiment_counts = df['sentiment'].value_counts()
sentiment_pct = df['sentiment'].value_counts(normalize=True) * 100

print(f"\nTop 5 Sentiment Values:")
print(f"{'Value':<20} {'Frequency':<15} {'Percentage':<15}")
print("-" * 50)
for value, freq in sentiment_counts.head(5).items():
    pct = sentiment_pct[value]
    print(f"{str(value):<20} {freq:<15} {pct:<15.2f}%")

print(f"\nMissing values: {df['sentiment'].isnull().sum()}")
print(f"\nBasic statistics:\n{df['sentiment'].describe()}")

# Create square histogram
plt.figure(figsize=(8, 8))
df['sentiment'].hist(bins=20, color='steelblue', edgecolor='black')
plt.xlabel('Sentiment', fontsize=20)
plt.ylabel('Frequency', fontsize=20)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.savefig('sentiment_histogram.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nHistogram saved as 'sentiment_histogram.png'")