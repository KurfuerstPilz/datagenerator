import requests
from pathlib import Path

# Directory where downloaded files will be stored
DOWNLOAD_DIR = Path("debs_zenodo_trading")
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

# CSV truncation configuration
LINES_TO_SKIP = 12
MAX_LINE_NUMBER = 20_000

# Files to download
FILES = [
    "https://zenodo.org/records/6382482/files/debs2022-gc-trading-day-12-11-21.csv?download=1"
]


def truncate_file(source_path, destination_path, lines_to_skip, max_line_number):
    """
    Remove the first N lines and truncate the file after
    the specified original line number.

    Example:
        lines_to_skip = 12
        max_line_number = 50000

    Result:
        Keeps original lines 13-50000 (inclusive).
    """

    lines_written = 0

    with source_path.open("rb") as source:
        with destination_path.open("wb") as destination:

            # Skip the first N lines
            for _ in range(lines_to_skip):
                line = source.readline()

                if not line:
                    raise ValueError(
                        f"File contains fewer than {lines_to_skip} lines."
                    )

            # Copy lines up to the specified original line number
            lines_to_keep = max_line_number - lines_to_skip

            for _ in range(lines_to_keep):
                line = source.readline()

                if not line:
                    break

                destination.write(line)
                lines_written += 1

    return lines_written


def download_file(url):
    filename = url.split("/")[-1].split("?")[0]
    filepath = DOWNLOAD_DIR / filename

    # Skip existing files
    if filepath.exists():
        print(f"[SKIPPED] {filename} already exists.")
        return

    # Temporary files
    raw_filepath = DOWNLOAD_DIR / (filename + ".raw")
    processed_filepath = DOWNLOAD_DIR / (filename + ".tmp")

    print(f"[DOWNLOADING] {filename}")

    try:
        # Download the original file
        response = requests.get(url, stream=True, timeout=(30, 300))
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0

        with open(raw_filepath, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
                    downloaded += len(chunk)

                    if total_size:
                        progress = downloaded / total_size * 100
                        print(f"\rProgress: {progress:.2f}%", end="")

        print(f"\n[COMPLETED] Downloaded {filename}")

        # Remove first 12 lines and truncate after line 50,000
        print(
            f"[PROCESSING] Keeping original lines "
            f"{LINES_TO_SKIP + 1}-{MAX_LINE_NUMBER}..."
        )

        lines_written = truncate_file(
            raw_filepath,
            processed_filepath,
            LINES_TO_SKIP,
            MAX_LINE_NUMBER
        )

        # Move the processed file to its final location
        processed_filepath.replace(filepath)

        print("[COMPLETED] File truncated successfully.")
        print(f"Original lines removed at beginning: {LINES_TO_SKIP}")
        print(f"Maximum original line number: {MAX_LINE_NUMBER}")
        print(f"Lines retained: {lines_written}")
        print(f"[SAVED] {filepath}")

        # Remove temporary raw file
        raw_filepath.unlink()

    except (
        requests.exceptions.RequestException,
        OSError,
        ValueError
    ) as e:

        print(f"\n[ERROR] Failed to download/process {filename}: {e}")

        # Remove potentially incomplete temporary files
        for temp_file in [raw_filepath, processed_filepath]:
            if temp_file.exists():
                temp_file.unlink()


def main():
    for url in FILES:
        download_file(url)

    print("\nAll downloads processed!")


if __name__ == "__main__":
    main()