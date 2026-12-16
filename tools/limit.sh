#!/bin/sh
# Run a command under a hard memory cap (default 2500M, override with MEM=...), single-threaded BLAS.
# A process that exceeds the cap is killed alone (exit 137) instead of exhausting the laptop's RAM.
exec systemd-run --user --scope -q -p MemoryMax="${MEM:-2500M}" -p MemorySwapMax=0 \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$@"
