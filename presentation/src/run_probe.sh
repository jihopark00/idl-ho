#!/bin/bash
# vnice.sh bash run_probe.sh <gpu> <dataset>   (exec keeps one plain `python` process)
# The run-id pattern lives here: vnice re-parses its arguments through `bash -c`, which breaks parentheses.
ROOT=/dev/shm/jihop2_levae
case "$2" in
  cifar) PAT='^(B|B128)_conv_d(64|128)_(ae|vae|sigreg|visreg|wae)_' ;;
  mnist) PAT='^M16_conv_d16_' ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=$ROOT/code/src:$ROOT/code TMPDIR=$ROOT/tmp PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$ROOT/.cache TORCH_HOME=$ROOT/.torch MPLCONFIGDIR=$ROOT/.mpl
cd $ROOT/code
exec $ROOT/env/eval_gpu/bin/python -u $ROOT/probe/probe.py "$2" $ROOT/probe/out "$PAT"
