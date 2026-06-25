#!/bin/bash
set -e

# Install python3-venv if missing
if ! python3 -m venv --help &>/dev/null; then
    echo "Installing python3-venv..."
    sudo apt-get update && sudo apt-get install -y python3-venv python3-pip
fi

# Create venv if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate
source .venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt

# Create .env if missing
if [ ! -f ".env" ]; then
    echo 'GOOGLE_API_KEY="your-api-key-here"' > .env
    echo ""
    echo "  .env file created — open it and paste your GOOGLE_API_KEY before continuing."
    echo ""
fi

echo "Setup complete. Virtual environment is active."
echo "Run 'source .venv/bin/activate' to activate it in a new terminal."
