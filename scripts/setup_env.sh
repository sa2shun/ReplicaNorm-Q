#!/usr/bin/env bash
set -euo pipefail

VENV_DIR=${1:-.venv}
PYTHON_BIN=${PYTHON_BIN:-python3}
REQUIREMENTS_FILE=${REQUIREMENTS_FILE:-requirements.txt}

if [ ! -f "${REQUIREMENTS_FILE}" ]; then
  echo "requirements file '${REQUIREMENTS_FILE}' not found" >&2
  exit 1
fi

if [ ! -d "${VENV_DIR}" ]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip

if [ -n "${PIP_FIND_LINKS:-}" ]; then
  # Offline / ローカルリポジトリを優先してインストール
  pip install --no-index --find-links "${PIP_FIND_LINKS}" -r "${REQUIREMENTS_FILE}"
elif [ -n "${TORCH_EXTRA_INDEX:-}" ]; then
  pip install --extra-index-url "${TORCH_EXTRA_INDEX}" -r "${REQUIREMENTS_FILE}"
else
  pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r "${REQUIREMENTS_FILE}"
fi

echo "Environment ready. activate with: source ${VENV_DIR}/bin/activate"
