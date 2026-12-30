import pandas as pd

INPUT_PATH = "data/real_resumes.csv"
OUTPUT_PATH = "data/resume_dataset.csv"

df = pd.read_csv(INPUT_PATH)
print("Original columns:", list(df.columns))

if "Resume" in df.columns:
    text_col = "Resume"
elif "Resume_str" in df.columns:
    text_col = "Resume_str"
else:
    raise ValueError(f"Could not find resume text column. Found: {list(df.columns)}")

clean_df = df[["Category", text_col]].rename(
    columns={"Category": "category", text_col: "resume_text"}
)

clean_df = clean_df.dropna(subset=["category", "resume_text"])
clean_df["resume_text"] = clean_df["resume_text"].astype(str).str.strip()
clean_df["category"] = clean_df["category"].astype(str).str.strip()
clean_df = clean_df[clean_df["resume_text"].str.len() > 50]
clean_df = clean_df.drop_duplicates(subset=["resume_text"])

counts = clean_df["category"].value_counts()
valid_categories = counts[counts >= 10].index
clean_df = clean_df[clean_df["category"].isin(valid_categories)]

clean_df.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved {len(clean_df)} unique resumes across {clean_df['category'].nunique()} categories -> {OUTPUT_PATH}")
print("\nSamples per category:")
print(clean_df["category"].value_counts())