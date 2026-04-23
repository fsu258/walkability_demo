#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_PATH="${ROOT_DIR}/config/walkability_config.yml"
ARGS=()

for arg in "$@"; do
  case "${arg}" in
    --smoke)
      ARGS+=("--smoke")
      ;;
    --config=*)
      CONFIG_PATH="${arg#--config=}"
      ;;
    *)
      ARGS+=("${arg}")
      ;;
  esac
done

python3 - <<'PY'
import importlib
required = [
    "pandas", "numpy", "matplotlib", "seaborn", "openpyxl",
    "geopandas", "osmnx", "networkx", "shapely", "pyproj",
    "folium", "mapclassify", "libpysal", "esda", "yaml",
]
missing = []
for module in required:
    try:
        importlib.import_module(module)
    except Exception:
        missing.append(module)

if missing:
    raise SystemExit("Missing required modules: " + ", ".join(missing))
PY

python3 "${ROOT_DIR}/src/walkability_analysis.py" --config "${CONFIG_PATH}" "${ARGS[@]}"
