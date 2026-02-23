import re
from pathlib import Path

import pandas as pd

# Update these two values based on the dataset you want to filter.
# This script filters by Job Title using positive/negative keyword lists.
_BASE_DIR = Path(__file__).resolve().parent
file_name = _BASE_DIR / "deduped no loc.csv"
column_to_filter = "jobtitle"

def pos_neg_filter():
    data = pd.read_csv(file_name, on_bad_lines="skip")
    
    pos = pd.read_csv(_BASE_DIR / "positive.csv").dropna(subset=["Keyword"])
    neg = pd.read_csv(_BASE_DIR / "negative.csv").dropna(subset=["Keyword"])

    pos_keys = pos.get('Keyword').tolist()
    pos_keys = [item.lower().strip() for item in pos_keys]


    neg_keys = neg.get('Keyword').tolist()
    neg_keys = [item.lower().strip() for item in neg_keys]


    it_keys = ['it ', ' it', ' it '] #Get IT titles
    
    pos_keys.append('it ')
    pos_keys.append(' it')
    pos_keys.append(' it ')

    pos_keys.append('cto ')
    pos_keys.append(' cto')
    pos_keys.append(' cto ')

    # Treat keywords as literal substrings (escape regex metacharacters).
    pp = "|".join(re.escape(k) for k in pos_keys if k)
    nn = "|".join(re.escape(k) for k in neg_keys if k)
    
    df = data
    specified_column_1 = column_to_filter #CHANGE SPECIFIED COLUMN HEADER FOR FILTER
    df = df.dropna(subset=[specified_column_1])

    titles = df[specified_column_1].astype(str).str.lower()
    pos_pattern = re.compile(pp) if pp else None
    neg_pattern = re.compile(nn) if nn else None

    if pos_pattern is None:
        raise ValueError("Positive keyword list is empty; cannot filter.")

    pos_mask = titles.str.contains(pos_pattern, regex=True, na=False)
    if neg_pattern is None:
        keep_mask = pos_mask
    else:
        neg_mask = titles.str.contains(neg_pattern, regex=True, na=False)
        keep_mask = pos_mask & ~neg_mask

    output_1 = df.loc[keep_mask]

    unfiltered = df.drop(index = output_1.index)
    
    filtered_name = file_name.with_suffix("").as_posix() + "_filtered.csv"
    unfiltered_name = file_name.with_suffix("").as_posix() + "_unfiltered.csv"
	
    output_1.to_csv(filtered_name, index = False)
    unfiltered.to_csv(unfiltered_name,index = False)
    
    
if __name__ == "__main__":
    pos_neg_filter()
