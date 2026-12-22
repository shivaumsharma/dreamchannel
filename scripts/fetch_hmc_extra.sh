#!/bin/sh
# Download the HMC nights not used so far (all except the 16 in data/raw/HMC/picked.txt),
# verifying each file against PhysioNet's SHA256SUMS. Safe to re-run: verified files are skipped.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SUMS="$ROOT/data/raw/HMC/SHA256SUMS.txt"
OUT="$ROOT/data/raw/HMC_extra"
BASE=https://physionet.org/files/hmc-sleep-staging/1.1/recordings
mkdir -p "$OUT"
for id in $(grep -o "SN[0-9]*\.edf" "$SUMS" | sed 's/\.edf//' | sort -u); do
  grep -qx "$id" "$ROOT/data/raw/HMC/picked.txt" && continue
  for f in "$id.edf" "${id}_sleepscoring.txt"; do
    want=$(grep "[ /]$f\$" "$SUMS" | cut -d' ' -f1)
    if [ -f "$OUT/$f" ] && [ "$(sha256sum "$OUT/$f" | cut -d' ' -f1)" = "$want" ]; then continue; fi
    for try in 1 2 3; do
      curl -sSL --retry 3 -o "$OUT/$f.part" "$BASE/$f" && mv "$OUT/$f.part" "$OUT/$f"
      [ "$(sha256sum "$OUT/$f" 2>/dev/null | cut -d' ' -f1)" = "$want" ] && break
      echo "retry $f ($try)"
    done
  done
  echo "$(date +%H:%M:%S) $id done"
done
echo ALL_DONE
