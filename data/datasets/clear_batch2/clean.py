import polars as pl

df = pl.read_csv("CLEAR_clean.csv")

text_columns = [c for c in df.columns if df[c].dtype == pl.String]
print(text_columns)

df = df.with_columns([
    pl.col(col)
      .str.replace_all("\r", " ")
      .str.replace_all("\n", " ")
      .alias(col)
    for col in text_columns
])

# Check that there are no more newline or carriage return characters
for col in text_columns:
    assert df[col].str.contains("\n").sum() == 0
    assert df[col].str.contains("\r").sum() == 0

df.write_csv("CLEAR_clean.csv")
