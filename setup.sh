#!/usr/bin/env bash
set -Eeuo pipefail

# Resolve the directory containing this script
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

VENV_DIR="$PROJECT_DIR/.venv"
REQUIREMENTS_FILE="$PROJECT_DIR/requirements.txt"
PROJECT_NAME="$(basename "$PROJECT_DIR")"

# Allow overriding the Python executable
PYTHON="${PYTHON:-python3}"

# Check prerequisites
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Error: Python executable '$PYTHON' not found." >&2
    exit 1
fi

if [[ ! -f "$REQUIREMENTS_FILE" ]]; then
    echo "Error: requirements.txt not found." >&2
    exit 1
fi

# Recreate virtual environment
echo "Removing existing virtual environment..."
rm -rf -- "$VENV_DIR"

echo "Creating virtual environment..."
"$PYTHON" -m venv "$VENV_DIR"

# Activate virtual environment
source "$VENV_DIR/bin/activate"

# Install dependencies
echo "Upgrading pip..."
python -m pip install --upgrade pip

echo "Installing requirements..."
python -m pip install -r "$REQUIREMENTS_FILE"

# Generate a valid kernel name from the project directory
KERNEL_NAME="$(printf '%s' "$PROJECT_NAME" \
    | tr '[:upper:]' '[:lower:]' \
    | tr -cs 'a-z0-9._-' '-')"

# Register Jupyter kernel
echo "Registering Jupyter kernel..."
python -m ipykernel install \
    --user \
    --name "$KERNEL_NAME" \
    --display-name "Python ($PROJECT_NAME)" \
    --replace

echo
echo "Environment successfully created!"
echo "Virtual environment: $VENV_DIR"
echo "Jupyter kernel: Python ($PROJECT_NAME)"