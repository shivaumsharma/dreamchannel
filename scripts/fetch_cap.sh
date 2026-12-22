#!/bin/sh
# Download the CAP Sleep Database records used here (narco1-5, rbd1-22, n1-16):
# hypnograms and gender-age.xlsx first, then the EDFs. Every file is checked
# against PhysioNet's SHA256SUMS.txt. Safe to re-run: verified files are skipped.
# PhysioNet capslpdb 1.0.0, ODC-BY 1.0, doi:10.13026/C2VC79.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/data/raw/CAP"
BASE=https://physionet.org/files/capslpdb/1.0.0
mkdir -p "$OUT"
[ -f "$OUT/SHA256SUMS.txt" ] || curl -sSL -o "$OUT/SHA256SUMS.txt" "$BASE/SHA256SUMS.txt"
IDS="$(seq -f 'narco%g' 1 5) $(seq -f 'n%g' 1 16) $(seq -f 'rbd%g' 1 22)"

get() {
  f=$1
  want=$(grep " $f\$" "$OUT/SHA256SUMS.txt" | cut -d' ' -f1)
  [ -n "$want" ] || { echo "NOT IN SUMS $f"; return; }
  if [ -f "$OUT/$f" ] && [ "$(sha256sum "$OUT/$f" | cut -d' ' -f1)" = "$want" ]; then return; fi
  for try in 1 2 3; do
    curl -sSL --retry 3 -C - -o "$OUT/$f.part" "$BASE/$f"
    if [ "$(sha256sum "$OUT/$f.part" 2>/dev/null | cut -d' ' -f1)" = "$want" ]; then
      mv "$OUT/$f.part" "$OUT/$f"; return
    fi
    echo "retry $f ($try)"; rm -f "$OUT/$f.part"
  done
  echo "FAILED $f"
}

get gender-age.xlsx
for id in $IDS; do get "$id.txt"; done
echo "$(date +%H:%M:%S) hypnograms done"
for id in $IDS; do get "$id.edf"; echo "$(date +%H:%M:%S) $id done"; done
echo ALL_DONE
