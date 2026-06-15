#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed or not available in PATH."
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "docker is not installed or not available in PATH."
  exit 1
fi

echo "Syncing Python environment with uv..."
uv sync

echo "Activating virtual environment..."
source "$PROJECT_ROOT/.venv/bin/activate"

echo "Starting Docker services..."
docker compose up -d

echo "Starting LangGraph Supervisor Agent..."
python main_graph.py
