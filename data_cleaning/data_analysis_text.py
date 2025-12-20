import pandas as pd
import re
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
import matplotlib.pyplot as plt

# Download required NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Load the data
df = pd.read_csv('merged_table.csv')

print("=" * 80)
print("TEXT ATTRIBUTE ANALYSIS")
print("=" * 80)

# Basic Statistics
print("\n--- BASIC STATISTICS ---")
print(f"Total records: {len(df)}")
print(f"Records with text: {df['text'].notna().sum()}")
print(f"Records missing text: {df['text'].isna().sum()}")
print(f"Average text length (characters): {df['text'].str.len().mean():.2f}")
print(f"Average text length (words): {df['text'].str.split().str.len().mean():.2f}")
print(f"Median text length (characters): {df['text'].str.len().median():.2f}")
print(f"Min text length: {df['text'].str.len().min()}")
print(f"Max text length: {df['text'].str.len().max()}")

# IQR (Interquartile Range)
text_lengths = df['text'].str.len().dropna()
q1 = text_lengths.quantile(0.25)
q3 = text_lengths.quantile(0.75)
iqr = q3 - q1
print(f"Q1 (25th percentile): {q1:.2f}")
print(f"Q3 (75th percentile): {q3:.2f}")
print(f"IQR (Interquartile Range): {iqr:.2f}")

# Most Common Words (excluding stopwords)
print("\n--- MOST COMMON WORDS (excluding stopwords) ---")
stop_words = set(stopwords.words('english'))
all_words = []

for text in df['text'].dropna():
    words = word_tokenize(text.lower())
    words = [w for w in words if w.isalnum() and w not in stop_words]
    all_words.extend(words)

word_counts = Counter(all_words)
print("Top 20 words:")
for word, count in word_counts.most_common(20):
    print(f"  {word}: {count}")

# Most Common Phrases (2-word and 3-word)
print("\n--- MOST COMMON PHRASES ---")
all_bigrams = []
all_trigrams = []

for text in df['text'].dropna():
    words = word_tokenize(text.lower())
    words = [w for w in words if w.isalnum()]
    
    bigrams = [' '.join(words[i:i+2]) for i in range(len(words)-1)]
    trigrams = [' '.join(words[i:i+3]) for i in range(len(words)-2)]
    
    all_bigrams.extend(bigrams)
    all_trigrams.extend(trigrams)

bigram_counts = Counter(all_bigrams)
trigram_counts = Counter(all_trigrams)

print("Top 10 2-word phrases:")
for phrase, count in bigram_counts.most_common(10):
    print(f"  {phrase}: {count}")

print("\nTop 10 3-word phrases:")
for phrase, count in trigram_counts.most_common(10):
    print(f"  {phrase}: {count}")

print("\n" + "=" * 80)


# Create histogram of text lengths
plt.figure(figsize=(8, 8))  # Make the plot more square
plt.hist(df['text'].str.len().dropna(), bins=50, edgecolor='black')
plt.xlabel('Text Length (characters)', fontsize=20)  # Increase x label size
plt.ylabel('Frequency', fontsize=20)  # Increase y label size
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('text_length_histogram.png')
plt.show()
