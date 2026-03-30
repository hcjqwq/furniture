#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSETS_DIR="${ASSETS_DIR:-$ROOT_DIR/furniture/env/models/assets/objects}"

if [[ ! -d "$ASSETS_DIR" ]]; then
  echo "Assets directory not found: $ASSETS_DIR" >&2
  exit 1
fi

TARGETS_FILE="$(mktemp)"
cleanup() {
  rm -f "$TARGETS_FILE"
}
trap cleanup EXIT

python - "$ASSETS_DIR" "$TARGETS_FILE" <<'PY'
import os
import sys

assets_dir = sys.argv[1]
out_path = sys.argv[2]
names = []
for fn in os.listdir(assets_dir):
    if fn.endswith(".xml"):
        names.append(fn[:-4])
names = sorted(set(names))
with open(out_path, "w", encoding="utf-8") as f:
    for n in names:
        f.write(n + "\n")
print(f"Found {len(names)} targets")
PY

cd "$ROOT_DIR"
python -m furniture.benchmark.cli compare --targets-file "$TARGETS_FILE" "$@"

