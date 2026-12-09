#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if command -v python3 >/dev/null 2>&1; then
  python3 setup.py "$@"
elif command -v python >/dev/null 2>&1; then
  python setup.py "$@"
else
  echo "Installing uv + managed Python 3.12..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  uv python install 3.12
  "$(uv python find 3.12)" setup.py "$@"
fi
