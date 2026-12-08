#!/bin/bash
# =============================================================================
# run-ips-suite-v3.sh
#
# Direct execution of ips-suite-v3.ipynb WITHOUT SLURM.
#
# Usage:
#   bash run-ips-suite-v3.sh ddr_base896
#   IPS_SEEDS=42 IPS_EPOCHS=1 bash run-ips-suite-v3.sh ddr_base896,ddr_mil66
#
# Environment variables:
#   IPS_SEEDS       Random seed (default: 42)
#   IPS_EPOCHS      Number of epochs (default: notebook configuration)
#   IPS_MODE        train / bench / eval_v2
#   IPS_WORKERS     Number of data-loader workers (default: 12)
#   IPS_DDR_DIR     Optional path to your DDR dataset
#   IPS_RSNA_DIR    Optional path to your RSNA dataset
#   IPS_PROJECT_DIR Optional project directory
#
# =============================================================================

set -Eeuo pipefail

# =============================================================================
# 1. PATHS AND CONFIGURATION
# =============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

NOTEBOOK="ips-suite-v3.ipynb"
NOTEBOOK_NAME="${NOTEBOOK%.ipynb}"

WORK_DIR="${IPS_PROJECT_DIR:-$SCRIPT_DIR/ips-project}"

if [[ "$WORK_DIR" != /* ]]; then
    WORK_DIR="$SCRIPT_DIR/$WORK_DIR"
fi

WORK_DIR="$(realpath -m "$WORK_DIR")"

DATA_ROOT="$WORK_DIR/data/datasets"
WORK_KAGGLE="$WORK_DIR/outputs"
BACKBONE_CACHE="$WORK_DIR/backbone_cache"
RESULTS_DIR="$WORK_DIR/results/$NOTEBOOK_NAME"

VENV_DIR="$WORK_DIR/venv"

DATASETS=(
    "samriddhibagchi/ddr-dataset-credits-to-authors"
    "iamtapendu/rsna-pneumonia-processed-dataset"
)

DDR_DIR_USER="${IPS_DDR_DIR:-}"
RSNA_DIR_USER="${IPS_RSNA_DIR:-}"

if [[ -n "$DDR_DIR_USER" ]]; then
    DDR_DIR_USER="$(realpath -m "$DDR_DIR_USER")"
fi

if [[ -n "$RSNA_DIR_USER" ]]; then
    RSNA_DIR_USER="$(realpath -m "$RSNA_DIR_USER")"
fi

RUN_NAME="${1:-core}"
TAG="$(printf '%s' "$RUN_NAME" | tr ',' '+' | cut -c1-50)"

# =============================================================================
# 2. ENVIRONMENT
# =============================================================================

export IPS_SEEDS="${IPS_SEEDS:-42}"
export IPS_EPOCHS="${IPS_EPOCHS:-}"
export IPS_MODE="${IPS_MODE:-train}"
export IPS_WORKERS="${IPS_WORKERS:-12}"

export TORCH_HOME="$BACKBONE_CACHE"
export HF_HOME="$BACKBONE_CACHE"
export HUGGINGFACE_HUB_CACHE="$BACKBONE_CACHE"

mkdir -p \
    "$WORK_DIR/logs" \
    "$DATA_ROOT" \
    "$WORK_KAGGLE" \
    "$BACKBONE_CACHE" \
    "$RESULTS_DIR" \
    "$WORK_DIR/cache"

cd "$WORK_DIR"

# =============================================================================
# 3. INITIALIZATION
# =============================================================================

echo "=================================================="
echo "IPS SUITE V3 - DIRECT EXECUTION (NO SLURM)"
echo "=================================================="
echo "Node       : $(hostname)"
echo "Started    : $(date)"
echo "Notebook   : $NOTEBOOK"
echo "Runs       : $RUN_NAME"
echo "Seed       : $IPS_SEEDS"
echo "Epochs     : ${IPS_EPOCHS:-notebook default}"
echo "Mode       : $IPS_MODE"
echo "Workers    : $IPS_WORKERS"
echo "Project    : $WORK_DIR"
echo "Results    : $RESULTS_DIR"
echo "=================================================="

# =============================================================================
# 4. CUDA / PYTHON MODULES
# =============================================================================

# Load modules if available (e.g. on an HPC server).
# These commands are optional for direct execution.

if type module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load cuda/12.6 2>/dev/null || true
    module load python/3.11.7 2>/dev/null || true
fi

echo ""
echo "[INFO] Python:"
python --version

echo ""
echo "[INFO] Checking notebook..."

if [[ ! -f "$SCRIPT_DIR/$NOTEBOOK" ]]; then
    echo "[ERROR] Notebook not found: $SCRIPT_DIR/$NOTEBOOK"
    exit 1
fi

echo "[OK] Notebook found."

# =============================================================================
# 5. KAGGLE CREDENTIALS
# =============================================================================

if [[ ! -f "$SCRIPT_DIR/kaggle.json" ]]; then
    echo "[ERROR] kaggle.json not found in $SCRIPT_DIR"
    exit 1
fi

export KAGGLE_CONFIG_DIR="$SCRIPT_DIR"

chmod 600 "$SCRIPT_DIR/kaggle.json"

echo "[OK] Kaggle credentials configured."

# =============================================================================
# 6. PREPARATION LOCK
# =============================================================================

echo ""
echo "[LOCK] Waiting for preparation lock..."

exec 9>"$WORK_DIR/.setup.lock"

flock 9

echo "[LOCK] Lock acquired."

# =============================================================================
# 7. VIRTUAL ENVIRONMENT
# =============================================================================

if [[ ! -d "$VENV_DIR" ]]; then

    echo "[SETUP] Creating virtual environment..."

    python -m venv "$VENV_DIR"

fi

source "$VENV_DIR/bin/activate"

if [[ ! -f "$WORK_DIR/.deps_ok" ]]; then

    echo "[SETUP] Installing dependencies..."

    pip install --upgrade pip --quiet

    pip install --quiet \
        torch \
        torchvision \
        --index-url https://download.pytorch.org/whl/cu126

    pip install --quiet \
        numpy \
        scikit-learn \
        matplotlib \
        Pillow \
        PyYAML \
        kaggle \
        six \
        nbconvert \
        tqdm \
        pandas \
        scipy \
        codecarbon

    touch "$WORK_DIR/.deps_ok"

else

    echo "[SETUP] Dependencies already installed."

fi

python -c "import six" 2>/dev/null || pip install --quiet six

# =============================================================================
# 8. DATASET DOWNLOAD / VERIFICATION
# =============================================================================

echo ""
echo "[CHECK] Checking datasets..."

for SLUG in "${DATASETS[@]}"; do

    DEST="$DATA_ROOT/$SLUG"

    case "$SLUG" in
        *ddr*)  OWN="$DDR_DIR_USER" ;;
        *rsna*) OWN="$RSNA_DIR_USER" ;;
        *)      OWN="" ;;
    esac

    if [[ -n "$OWN" ]]; then

        if [[ -d "$OWN" ]]; then
            echo "[OK] $SLUG : using local dataset $OWN"
            continue
        fi

        echo "[ERROR] Dataset directory not found: $OWN"
        exit 1

    fi

    if [[ -d "$DEST" ]] && [[ -n "$(ls -A "$DEST" 2>/dev/null)" ]]; then

        echo "[OK] $SLUG already available."

    else

        echo "[DOWNLOAD] Downloading $SLUG..."

        mkdir -p "$DEST"

        kaggle datasets download \
            -d "$SLUG" \
            -p "$DEST" \
            --unzip

        echo "[OK] Download completed."

    fi

done

echo "[OK] All datasets verified."

flock -u 9

echo "[LOCK] Preparation lock released."

# =============================================================================
# 9. NOTEBOOK → PYTHON CONVERSION
# =============================================================================

echo ""
echo "[CONVERT] Converting notebook to Python..."

SCRIPT_BASE="_run_${NOTEBOOK_NAME}_${TAG}_s${IPS_SEEDS}_${SLURM_JOB_ID:-local}_$$"

SCRIPT_PY="${SCRIPT_BASE}.py"

# Remove possible stale files with this unique name.
rm -f "${SCRIPT_BASE}.py" "${SCRIPT_BASE}.txt"

# Explicitly request Python output.
jupyter nbconvert \
    --to python \
    --output "$SCRIPT_BASE" \
    --output-dir "$WORK_DIR" \
    "$SCRIPT_DIR/$NOTEBOOK"

# Check generated filename.
if [[ -f "${SCRIPT_BASE}.py" ]]; then

    SCRIPT_PY="${SCRIPT_BASE}.py"

elif [[ -f "${SCRIPT_BASE}.txt" ]]; then

    echo "[PATCH] Converting generated .txt file to .py..."

    mv "${SCRIPT_BASE}.txt" "${SCRIPT_BASE}.py"

    SCRIPT_PY="${SCRIPT_BASE}.py"

else

    echo "[ERROR] Python script was not generated."

    echo "[DEBUG] Generated files:"
    ls -lah "${SCRIPT_BASE}"* 2>/dev/null || true

    exit 1

fi

echo "[OK] Python script generated: $SCRIPT_PY"

# =============================================================================
# 10. PATCH GENERATED PYTHON SCRIPT
# =============================================================================

echo ""
echo "[PATCH] Cleaning generated Python script..."

python - "$SCRIPT_PY" "$WORK_KAGGLE" <<'PYEOF'

import re
import sys

script = sys.argv[1]
wk = sys.argv[2]

print(f"[PATCH] Reading: {script}")

with open(script, "r", encoding="utf-8") as f:
    src = f.read()

# 1. Remove Jupyter !pip install commands.
src = re.sub(
    r'^.*!pip install.*$',
    '',
    src,
    flags=re.MULTILINE
)

# 2. Remove get_ipython() calls.
src = re.sub(
    r'^(\s*)get_ipython\(\).*?$',
    r'\1pass  # removed Jupyter magic',
    src,
    flags=re.MULTILINE
)

# 3. Replace Kaggle working directory.
src = src.replace(
    "'/kaggle/working'",
    repr(wk)
)

src = src.replace(
    '"/kaggle/working"',
    repr(wk)
)

src = re.sub(
    r"(['\"])/kaggle/working",
    lambda m: m.group(1) + wk,
    src
)

# 4. Replace tqdm.notebook with tqdm.
src = src.replace(
    "from tqdm.notebook import tqdm",
    "from tqdm import tqdm"
)

# 5. Prevent plots from blocking execution.
src = re.sub(
    r'\bplt\.show\(\)',
    "plt.close('all')",
    src
)

with open(script, "w", encoding="utf-8") as f:
    f.write(src)

print("[PATCH] Jupyter magics removed.")
print(f"[PATCH] Kaggle paths redirected to: {wk}")
print("[PATCH] tqdm converted.")
print("[PATCH] Patch completed successfully.")

PYEOF

echo "[OK] Python script patched."

# =============================================================================
# 11. ENVIRONMENT VARIABLES FOR NOTEBOOK
# =============================================================================

export IPS_WORK="$WORK_KAGGLE"

export IPS_RESULTS="$RESULTS_DIR"

export IPS_DDR_DIR="${DDR_DIR_USER:-$DATA_ROOT/samriddhibagchi/ddr-dataset-credits-to-authors/DDR-dataset}"

export IPS_RSNA_DIR="${RSNA_DIR_USER:-$DATA_ROOT/iamtapendu/rsna-pneumonia-processed-dataset}"

export IPS_RUNS="$RUN_NAME"

export IPS_CACHE_DIR="${IPS_CACHE_DIR:-$WORK_DIR/cache}"

export IPS_CACHE="${IPS_CACHE:-ddr}"

export IPS_V2_CKPT="${IPS_V2_CKPT:-$WORK_DIR/results/ips-suite/checkpoints}"

export IPS_FORCE="${IPS_FORCE:-0}"

export IPS_DDR_GEOMETRY="${IPS_DDR_GEOMETRY:-retina}"

echo ""
echo "[ENV] Configuration:"
echo "  Runs       : $IPS_RUNS"
echo "  Seeds      : $IPS_SEEDS"
echo "  Epochs     : ${IPS_EPOCHS:-notebook default}"
echo "  Mode       : $IPS_MODE"
echo "  Workers    : $IPS_WORKERS"
echo "  DDR        : $IPS_DDR_DIR"
echo "  RSNA       : $IPS_RSNA_DIR"
echo "  Results    : $IPS_RESULTS"

# =============================================================================
# 12. VERIFY DATA DIRECTORIES
# =============================================================================

echo ""
echo "[CHECK] Verifying dataset directories..."

for d in "$IPS_DDR_DIR" "$IPS_RSNA_DIR"; do

    if [[ ! -d "$d" ]]; then

        echo "[ERROR] Dataset directory not found: $d"

        echo "[DEBUG] Available dataset directories:"

        find "$DATA_ROOT" -maxdepth 5 -type d | head -40

        exit 1

    fi

done

echo "[OK] Both datasets are available."

# =============================================================================
# 13. GPU INFORMATION
# =============================================================================

echo "Check for GPU"

if python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    python -c "import torch; print(f'GPU available: {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}')"
else
    echo "[WARNING] No GPU visible to PyTorch."
fi

# =============================================================================
# 14. RUN NOTEBOOK SCRIPT
# =============================================================================

echo ""
echo "=================================================="
echo "[RUN] Starting experiments..."
echo "Started: $(date)"
echo "=================================================="

STAMP=".stamp_local_$$"

touch "$STAMP"

set +e

python "$SCRIPT_PY"

EXIT_CODE=$?

set -e

echo ""
echo "=================================================="
echo "Finished: $(date)"
echo "Exit code: $EXIT_CODE"
echo "=================================================="

# =============================================================================
# 15. RESULTS SUMMARY
# =============================================================================

if [[ $EXIT_CODE -eq 0 ]]; then

    rm -f "$SCRIPT_PY"

    echo ""
    echo "[DONE] Experiments completed successfully."

    echo ""
    echo "Results directory:"
    echo "$RESULTS_DIR"

    RD="$RESULTS_DIR"

    echo ""
    echo "================ CHECKPOINTS ================"

    find "$RD" \
        -path "*/checkpoints/*" \
        -name "*_weights.pt" \
        -newer "$STAMP" \
        2>/dev/null |
    sort |
    while read -r f; do

        printf "  %-52s %s MB\n" \
            "$(basename "$f")" \
            "$(du -m "$f" | cut -f1)"

    done

    echo ""
    echo "================ EXPERIMENT RESULTS ================"

    find "$RD" \
        -path "*/experiments/*" \
        -name "*_result.json" \
        -newer "$STAMP" \
        2>/dev/null |
    sort |
    while read -r f; do

        python - "$f" <<'PYEOF2'

import json
import sys

r = json.load(open(sys.argv[1]))

k = r["main_metric"]

print(
    f"  {r['run_name']:28s} "
    f"best epoch {r['best_epoch']:3d} "
    f"val {k} {r['val'].get(k, float('nan')):.4f} "
    f"TEST {k} {r['test'].get(k, float('nan')):.4f}"
)

PYEOF2

    done

    echo ""
    echo "[INFO] Files generated:"
    find "$RD" -type f -newer "$STAMP" 2>/dev/null | wc -l

else

    echo ""
    echo "[ERROR] Experiment execution failed."
    echo "Exit code: $EXIT_CODE"
    echo ""
    echo "Generated Python script preserved for debugging:"
    echo "$WORK_DIR/$SCRIPT_PY"

fi

# =============================================================================
# 16. CLEANUP
# =============================================================================

rm -f "$STAMP"

deactivate

echo ""
echo "=================================================="
echo "IPS SUITE V3 FINISHED"
echo "=================================================="

exit "$EXIT_CODE"
