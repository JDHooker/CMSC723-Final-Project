import pandas as pd

# Load the data
df = pd.read_csv('merged_table.csv')

# Analyze country attribute
print("=" * 60)
print("COUNTRY ATTRIBUTE ANALYSIS")
print("=" * 60)

# Get value counts
country_counts = df['country'].value_counts()
total_records = len(df)

# Calculate percentages
country_percentages = (country_counts / total_records) * 100

# Create summary dataframe
country_summary = pd.DataFrame({
    'Country': country_counts.index,
    'Frequency': country_counts.values,
    'Percentage': country_percentages.values
})

print(f"\nTotal Records: {total_records}")
print(f"Unique Countries: {df['country'].nunique()}")
print(f"Missing Values: {df['country'].isna().sum()}")

print("\n" + "=" * 60)
print("TOP 10 LOCATIONS BY FREQUENCY")
print("=" * 60)
print(country_summary.head(151).to_string(index=False))

# Save results to file
country_summary.to_csv('country_analysis.csv', index=False)
print("\n✓ Results saved to 'country_analysis.csv'")