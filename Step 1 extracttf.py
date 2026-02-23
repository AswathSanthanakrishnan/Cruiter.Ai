import pandas as pd
import re

# Try to import tqdm for progress bars, fallback to no-op if not available
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc="", unit=""):
        return iterable

print("Loading input files...")
# Load input files
df = pd.read_csv("single.csv", usecols=["jobdescription"])
df["jobdescription"] = df["jobdescription"].str.lower().fillna("")

lib = pd.read_csv("singlelib.csv")
lib.columns = lib.columns.str.lower()

# Extract tag lists
listname1 = lib['tag filter 1'].dropna().tolist()
listname2 = lib['tag filter 2'].dropna().tolist()
listname3 = lib['tag filter 3'].dropna().tolist()
altname1 = lib['alt names 1'].dropna().tolist()
altname2 = lib['alt names 2'].dropna().tolist()

total_patterns = len(listname1) + len(listname2) + len(listname3)
print(f"Processing {len(df):,} job descriptions against {total_patterns:,} tech tags...")

# Pre-compile regex patterns for better performance
def compile_patterns(keywords):
    """Pre-compile regex patterns for all keywords"""
    patterns = []
    for keyword in keywords:
        try:
            # Check if it contains regex special characters that suggest it's a pattern
            if any(char in keyword for char in ['(', ')', '[', ']', '+', '*', '?', '^', '$', '|', '\\']):
                # It's already a regex pattern, compile it directly
                pattern = re.compile(keyword, re.IGNORECASE)
            else:
                # Regular keyword, use word boundaries
                pattern = re.compile(r'\b' + re.escape(keyword) + r'\b', re.IGNORECASE)
            patterns.append(pattern)
        except re.error as e:
            # Fallback to simple word boundary if regex fails
            print(f"Warning: Regex error for '{keyword}': {e}. Using simple pattern.")
            pattern = re.compile(r'\b' + re.escape(str(keyword)) + r'\b', re.IGNORECASE)
            patterns.append(pattern)
    return patterns

# Compile patterns for all three filter lists
print("Compiling regex patterns...")
patterns1 = compile_patterns(listname1)
patterns2 = compile_patterns(listname2)
patterns3 = compile_patterns(listname3)

# Initialize matches as lists for each row (more efficient than string concatenation)
matches_list = [[] for _ in range(len(df))]

# Process tag filter 1
print("Matching tag filter 1...")
for i, pattern in enumerate(tqdm(patterns1, desc="Filter 1", unit="pattern")):
    keyword = listname1[i]
    # Process all texts for this pattern
    for idx, text in enumerate(df["jobdescription"]):
        count = len(pattern.findall(text))
        if count > 0:
            matches_list[idx].extend([keyword] * count)

# Process tag filter 2
print("Matching tag filter 2...")
for i, pattern in enumerate(tqdm(patterns2, desc="Filter 2", unit="pattern")):
    keyword = listname2[i]
    alt = altname1[i] if i < len(altname1) and pd.notna(altname1[i]) else keyword
    for idx, text in enumerate(df["jobdescription"]):
        count = len(pattern.findall(text))
        if count > 0:
            matches_list[idx].extend([alt] * count)

# Process tag filter 3
print("Matching tag filter 3...")
for i, pattern in enumerate(tqdm(patterns3, desc="Filter 3", unit="pattern")):
    keyword = listname3[i]
    alt = altname2[i] if i < len(altname2) and pd.notna(altname2[i]) else keyword
    for idx, text in enumerate(df["jobdescription"]):
        count = len(pattern.findall(text))
        if count > 0:
            matches_list[idx].extend([alt] * count)

# Convert lists to comma-separated strings
print("Converting matches to strings...")
df["Match 1"] = [",".join(matches) if matches else "" for matches in tqdm(matches_list, desc="Converting", unit="row")]

# Clean up any extra commas
df["Match 1"] = df["Match 1"].str.strip(",").str.replace(r",+", ",", regex=True)

# Save output
print("Saving results...")
df_out = pd.read_csv("single.csv")  # original
df_out["Match 1"] = df["Match 1"]
df_out.to_csv("single_filtered_matched.csv", index=False)

print("✅ Done. Duplicates are now included.")
