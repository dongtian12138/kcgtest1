#!/usr/bin/env bash
# No global packages, no changing the user's shell.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
py="${PYTHON:-python3.12}"
command -v "$py" >/dev/null || { echo '请安装 Python 3.12 与 venv。' >&2; exit 1; }
"$py" -c 'import sys,platform;sys.exit(0 if sys.version_info[:2]==(3,12) and sys.platform=="linux" and platform.machine()=="x86_64" else "此安装脚本对应 Linux x86_64 和 Python 3.12。其他平台可用虚拟机或 WSL2。")'
for x in g++ zstd sha256sum; do command -v "$x" >/dev/null || { echo "找不到 $x，见 README 的系统依赖。" >&2; exit 1; }; done
if [[ ! -x assembly/.venv/bin/python ]]; then
    "$py" -m venv assembly/.venv
fi
venv="$root/assembly/.venv/bin/python"
"$venv" -c 'import sys;sys.exit(0 if sys.version_info[:2]==(3,12) else "已有虚拟环境的 Python 版本不同，请使用新的检出目录")'
"$venv" -m pip install --disable-pip-version-check --only-binary=:all: -r requirements-lock.txt
"$venv" -m pip check
"$venv" -B -c 'import sys, mujoco,numpy,scipy,cv2,fcl,igl,embreex;print("Python",sys.version.split()[0],"MuJoCo",mujoco.__version__,"NumPy",numpy.__version__,"SciPy",scipy.__version__)'
(cd assembly && sha256sum -c --quiet sources.sha256)
bash assembly/run.sh --help >/dev/null
python3 -B scripts/check.py
echo '运行环境和模拟程序核对完成。可执行 python3 scripts/reproduce.py run 1864_uniform'
