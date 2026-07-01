#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
WEB_DIR="$ROOT_DIR/webapp"
PORT="${PORT:-8080}"

if [ ! -d "$WEB_DIR" ]; then
  echo "Error: web directory not found at $WEB_DIR"
  exit 1
fi

echo "./start_webapp.sh - Start web application"
echo "http://localhost:${PORT}"

cd "$WEB_DIR"
exec /usr/local/bin/python3 -m http.server "$PORT"
