import kagglehub
import shutil
from pathlib import Path

# Define directories
base_dir = Path.cwd()
tmp_dir = base_dir / "retailrocket_kaggle_tmp"
output_dir = base_dir / "retailrocket_kaggle"

# Download the latest version into the temporary directory
download_path = Path(kagglehub.dataset_download(
    "retailrocket/ecommerce-dataset",
    output_dir=str(tmp_dir),
    force_download=True
))

# Find all CSV files (including files in subdirectories)
csv_files = list(download_path.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {download_path}")

# Create the final output directory
output_dir.mkdir(parents=True, exist_ok=True)

# Copy CSV files while preserving the directory structure
for csv_file in csv_files:
    relative_path = csv_file.relative_to(download_path)
    destination = output_dir / relative_path

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csv_file, destination)

# Remove the temporary directory after successful copying
shutil.rmtree(tmp_dir)

print(f"Successfully copied {len(csv_files)} CSV files to: {output_dir}")
print("Temporary directory removed.")