#!/usr/bin/env bash
# setup.sh — one-shot local setup for this project.
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh

set -e

echo "== 1. Creating virtual environment =="
python3 -m venv venv
source venv/bin/activate

echo "== 2. Upgrading pip =="
pip install --upgrade pip

echo "== 3. Installing dependencies (this can take a few minutes) =="
pip install -r requirements.txt

echo "== 4. Setting up .env =="
if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env from .env.example — EDIT IT NOW and add your ANTHROPIC_API_KEY"
else
    echo ".env already exists, skipping"
fi

echo "== 5. Building the Version 4 FAISS index from ./data =="
python ingest.py

echo "== 6. Building the Version 4 example SQLite database =="
python db_search_tool.py

echo ""
echo "Setup complete."
echo ""
echo "Next steps:"
echo "  1. Make sure ANTHROPIC_API_KEY is set in .env"
echo "  2. Activate the venv in new terminals with: source venv/bin/activate"
echo "  3. Run any version, e.g.:"
echo "       python basic_rag.py"
echo "       python agentic_rag.py"
echo "       python agentic_rag_langgraph.py"
echo "       python agentic_rag_full.py"
