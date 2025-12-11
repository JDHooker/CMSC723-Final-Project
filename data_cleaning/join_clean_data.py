import pandas as pd

# Filenames
main_file = "main_table.csv"
gender_file = "gender_table.csv"
location_file = "location_table.csv"
output_file = "merged_table.csv"

# Read source tables
main_df = pd.read_csv(main_file)
gender_df = pd.read_csv(gender_file)
location_df = pd.read_csv(location_file)


if "UserID" not in main_df.columns or "LocationID" not in main_df.columns:
    raise ValueError("main_table.csv must contain columns: UserID, LocationID")

if "UserID" not in gender_df.columns or "Gender" not in gender_df.columns:
    raise ValueError("gender_table.csv must contain columns: UserID, Gender")

if "LocationID" not in location_df.columns or "Country" not in location_df.columns:
    raise ValueError("location_table.csv must contain columns: LocationID, Country")

# Merge gender on UserID
merged_df = main_df.merge(
    gender_df[["UserID", "Gender"]],
    on="UserID",
    how="left"
)

# Merge country on LocationID
merged_df = merged_df.merge(
    location_df[["LocationID", "Country"]],
    on="LocationID",
    how="left"
)

# Keep only specified columns
columns_to_keep = ["text", "Sentiment", "Country", "Gender"]
merged_df = merged_df[columns_to_keep]
merged_df.columns = merged_df.columns.str.lower()

# Print data statistics
print(f"Total rows: {len(merged_df)}")
print(f"Total columns: {len(merged_df.columns)}")
print("\nColumn data types:")
print(merged_df.dtypes)
print("\nMissing values:")
print(merged_df.isnull().sum())
print("\nBasic statistics:")
print(merged_df.describe())

# Drop rows with missing values
merged_df = merged_df.dropna()

# Print data statistics
print(f"Total rows: {len(merged_df)}")
print(f"Total columns: {len(merged_df.columns)}")
print("\nColumn data types:")
print(merged_df.dtypes)
print("\nMissing values:")
print(merged_df.isnull().sum())
print("\nBasic statistics:")
print(merged_df.describe())

# And then only keep the first 1000 rows
# merged_df = merged_df.head(1000)

# Save result
merged_df.to_csv(output_file, index=False)
print(f"Joined data written to {output_file}")

# Save result as a json file as well
json_output_file = "merged_table.jsonl"
merged_df.to_json(json_output_file, orient="records", lines=True)
print(f"Joined data written to {json_output_file}")