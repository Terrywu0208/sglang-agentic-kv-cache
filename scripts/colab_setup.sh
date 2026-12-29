#!/usr/bin/env bash
# Colab session setup for this project — run FIRST in every session.
# Idempotent. Encodes the verified W1 recipe (docs/w1-findings.md):
# conda-forge Python 3.12 env (never accept Anaconda default-channel
# ToS), sglang[all]==1.0.0, and the disclosed Colab cgroup environment
# patch (patches/colab-host-memory-cgroup.patch) without which stock
# 1.0.0 HiCache crashes on Colab.
set -euo pipefail

nvidia-smi | head -12 || true  # pipefail + head SIGPIPE would kill the script
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if [[ "$GPU" != *"L4"* ]]; then
  echo "STOP: allocated GPU is '$GPU', formal numbers are L4-only." >&2
  exit 1
fi

if [ ! -x /opt/miniconda/bin/conda ]; then
  curl -sSL -o /tmp/miniconda.sh \
    https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash /tmp/miniconda.sh -b -p /opt/miniconda
fi
export PATH=/opt/miniconda/bin:$PATH

if ! conda env list | grep -q "^sgl "; then
  conda create -y -n sgl --override-channels -c conda-forge python=3.12
fi

env -u PYTHONPATH conda run -n sgl pip install -q "sglang[all]==1.0.0"
env -u PYTHONPATH conda run -n sgl python -c \
  "import sglang, torch; print('sglang', sglang.__version__, '| torch', torch.__version__, '| gpu', torch.cuda.get_device_name(0))"

# Disclosed environment patch: catch ValueError in host-memory probing.
HM=$(env -u PYTHONPATH conda run -n sgl python -c \
  "import sglang.srt.mem_cache.host_memory as m; print(m.__file__)")
if grep -q "except (OSError, RuntimeError) as exc:" "$HM"; then
  cp "$HM" /tmp/host_memory.py.orig
  sed -i 's/except (OSError, RuntimeError) as exc:/except (OSError, RuntimeError, ValueError) as exc:/' "$HM"
  echo "cgroup env patch applied to $HM"
else
  echo "cgroup env patch already applied (or source changed — verify manually)"
fi
grep -n "except (OSError, RuntimeError" "$HM"

echo "SETUP OK"
