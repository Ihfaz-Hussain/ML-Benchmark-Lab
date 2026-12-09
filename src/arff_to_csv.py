from pathlib import Path

import pandas as pd
from scipy.io import arff

# Define file paths
data_dir = Path(__file__).resolve().parents[1] / "data"
input_file = data_dir / "raw" / "ionosphere.arff"
output_file = data_dir / "processed" / "dataset.csv"

# Load ARFF file
data, metadata = arff.loadarff(input_file)

# Convert to Pandas DataFrame
df = pd.DataFrame(data)

# Decode byte strings into regular strings
for column in df.select_dtypes(include=["object"]).columns:
    df[column] = df[column].apply(
        lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
    )

# Save as CSV
output_file.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_file, index=False)

# Verify conversion
print("Conversion successful!")
print("Dataset shape:", df.shape)
print("Column names:", df.columns.tolist())
print(df.head())
