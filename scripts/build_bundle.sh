#!/usr/bin/env bash
set -euo pipefail

NODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
NODE_NAME="operator-rekep-policy"
ARCH="$(uname -m)"

if [[ "$(uname -s)" != Linux ]]; then
  printf 'Build this Linux Node on the target Linux architecture (for example WSL Ubuntu or a Linux host).\n' >&2
  exit 1
fi
if [[ "${ARCH}" != "x86_64" ]]; then
  printf 'This release targets linux/x86_64; current architecture is %s. Update node.json or build on x86_64.\n' "${ARCH}" >&2
  exit 1
fi

PYTHON="${REKEP_NODE_PYTHON:-${NODE_ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
  printf 'Missing Python interpreter: %s\n' "${PYTHON}" >&2
  printf 'Create the build environment first:\n' >&2
  printf '  python3 -m venv .venv\n' >&2
  printf '  .venv/bin/pip install -e ".[dora]" pyinstaller\n' >&2
  exit 1
fi
if ! "${PYTHON}" -I -c 'import PyInstaller, dora, forge_msgs, pyarrow, numpy, scipy, yaml' >/dev/null 2>&1; then
  printf 'Missing build/runtime dependencies for %s.\n' "${PYTHON}" >&2
  printf 'Install them with:\n' >&2
  printf '  %s -m pip install -e ".[dora]" pyinstaller\n' "${PYTHON}" >&2
  exit 1
fi

VERSION="$("${PYTHON}" -I -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["project"]["version"])' "${NODE_ROOT}/pyproject.toml")"
OUT_ROOT="${REKEP_NODE_BUNDLE_OUTPUT_DIR:-${NODE_ROOT}/dist/release}"
mkdir -p "${OUT_ROOT}"
OUT_ROOT="$(cd -- "${OUT_ROOT}" && pwd)"
ARCHIVE="${OUT_ROOT}/${NODE_NAME}-${VERSION}-linux-${ARCH}.tar.gz"
if [[ -e "${ARCHIVE}" ]]; then
  printf 'Refusing to overwrite existing archive: %s\n' "${ARCHIVE}" >&2
  exit 1
fi

# Build in a clean intermediate directory; never include a development venv or secrets.
BUILD_ROOT="$(mktemp -d)"
trap 'rm -rf -- "${BUILD_ROOT}"' EXIT

"${PYTHON}" -m PyInstaller \
  --noconfirm --clean --onedir \
  --name "${NODE_NAME}" \
  --paths "${NODE_ROOT}/src" \
  --hidden-import rekep_policy.dora.main \
  --hidden-import pyarrow \
  --collect-all dora \
  --collect-all forge_msgs \
  --distpath "${BUILD_ROOT}/dist" \
  --workpath "${BUILD_ROOT}/build" \
  --specpath "${BUILD_ROOT}" \
  "${NODE_ROOT}/scripts/entrypoint.py"

PACKAGE_ROOT="${BUILD_ROOT}/dist/${NODE_NAME}"
mkdir -p "${PACKAGE_ROOT}/third_party"
cp -R "${NODE_ROOT}/configs" "${PACKAGE_ROOT}/configs"
cp -R "${NODE_ROOT}/assets" "${PACKAGE_ROOT}/assets"
cp -R "${NODE_ROOT}/third_party/rekep-ref" "${PACKAGE_ROOT}/third_party/rekep-ref"
cp "${NODE_ROOT}/LICENSE" "${NODE_ROOT}/NOTICE" "${PACKAGE_ROOT}/"
find "${PACKAGE_ROOT}/configs" "${PACKAGE_ROOT}/assets" "${PACKAGE_ROOT}/third_party" \
  -type d -name __pycache__ -prune -exec rm -rf {} +
find "${PACKAGE_ROOT}/configs" "${PACKAGE_ROOT}/assets" "${PACKAGE_ROOT}/third_party" \
  -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
chmod 0755 "${PACKAGE_ROOT}/${NODE_NAME}"

# Check the frozen executable outside the source tree without model credentials.
(
  cd -- "${BUILD_ROOT}"
  "${PACKAGE_ROOT}/${NODE_NAME}" dora \
    --config "${PACKAGE_ROOT}/configs/policy.yaml" \
    --check-config
)

STAGED_ARCHIVE="${BUILD_ROOT}/${NODE_NAME}.tar.gz"
tar -czf "${STAGED_ARCHIVE}" -C "${BUILD_ROOT}/dist" "${NODE_NAME}"
"${PYTHON}" "${NODE_ROOT}/scripts/verify_bundle.py" "${STAGED_ARCHIVE}"
mv -- "${STAGED_ARCHIVE}" "${ARCHIVE}"
(
  cd -- "${OUT_ROOT}"
  sha256sum "$(basename -- "${ARCHIVE}")" > "${ARCHIVE}.sha256"
)
printf 'Node archive: %s\nChecksum: %s\n' "${ARCHIVE}" "${ARCHIVE}.sha256"
