#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.cache/mpl"
py="$PWD/.venv/bin/python"
case "${1:-check}" in
  tune) "$py" tune.py ;;
  status) "$py" tune.py --status ;;
  check) "$py" verify.py ;;
  demo) "$py" verify.py --replay one ;;
  replay) "$py" verify.py --replay all ;;
  video) "$py" inference.py --device cpu --checkpoint logs/baseline/model_1000.pt --episodes 1 --record logs/demo.mp4 ;;
  metrics) "$py" metrics.py ;;
  train)
    out="runs/$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$out"
    cp train.py inference.py series.py config.py device_utils.py metrics.py verify.py "$out/"
    echo "Новая серия: $out"
    DEVICE=cpu "$py" "$out/series.py"
    "$py" "$out/verify.py" ;;
  *) echo 'Использование: bash run.sh [check|demo|replay|video|metrics|train|tune|status]' >&2; exit 2 ;;
esac
