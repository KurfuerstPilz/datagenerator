import requests
from pathlib import Path

# Directory where downloaded files will be stored
DOWNLOAD_DIR = Path("debs_zenodo_trading")
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Files to download
FILES = [
    "https://zenodo.org/records/6382482/files/debs2022-gc-trading-day-12-11-21.csv?download=1",
    "https://zenodo.org/records/6382482/files/debs2022-gc-trading-day-13-11-21.csv?download=1"
]

def download_file(url):
    filename = url.split("/")[-1].split("?")[0]
    filepath = DOWNLOAD_DIR / filename

    # Skip existing files
    if filepath.exists():
        print(f"[SKIPPED] {filename} already exists.")
        return

    print(f"[DOWNLOADING] {filename}")

    try:
        response = requests.get(url, stream=True, timeout=(30, 300))
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0

        with open(filepath, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
                    downloaded += len(chunk)

                    if total_size:
                        progress = downloaded / total_size * 100
                        print(f"\rProgress: {progress:.2f}%", end="")

        print(f"\n[COMPLETED] {filename}")

    except requests.exceptions.RequestException as e:
        print(f"\n[ERROR] Failed to download {filename}: {e}")

        # Remove potentially incomplete file
        if filepath.exists():
            filepath.unlink()


def main():
    for url in FILES:
        download_file(url)

    print("\nAll downloads processed!")


if __name__ == "__main__":
    main()
