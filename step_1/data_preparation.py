import pandas as pd

columns = [
    "id",
    "label",
    "statement",
    "subject",
    "speaker",
    "speaker_job",
    "state_info",
    "party_affiliation",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts"
]

df = pd.read_csv("data/train.tsv", sep="\t", header=None, names=columns)

df = df[["label", "statement"]].copy()
df = df.dropna()

real_labels = ["true", "mostly-true", "half-true"]
df["binary_label"] = df["label"].apply(lambda x: "real" if x in real_labels else "fake")

df["clean_statement"] = (
    df["statement"]
    .astype(str)
    .str.lower()
    .str.replace(r"http\S+", "", regex=True)
    .str.replace(r"[^a-z0-9\s]", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

df.to_csv("cleaned_fake_news_data.csv", index=False)

print("✅ Step 1 complete: Data cleaned and saved.")
print("Rows:", len(df))
print(df["binary_label"].value_counts())