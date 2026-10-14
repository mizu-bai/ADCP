#!/bin/bash
# A/B on one binary: the flat two-kernel path (ADCP_COOP=0) against the
# cooperative path, same seed, then a byte comparison of the output.
set -u
BIN=$1; STEPS=${2:-20000}
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
T=3NJG
D=$HOME/MetaNovas/s3a-ab
rm -rf $D; mkdir -p $D; cd $D || exit 1
S=$HOME/MetaNovas/adcp-cluster/$T
cp -a "$S"/{constrains,pep.pdb,pepH.pdb,recH.pdb,recH.pdbqt,ramaprob.data,seq.txt} . 2>/dev/null
cp "$S/$T.trg" .
unzip -o -q "$T.trg"; find . -name "*.map" -exec cp {} . \; 2>/dev/null
$HOME/.conda/envs/openmm-env/bin/python - "$T.trg" "$T" <<'PY'
import io, sys, zipfile
import numpy as np
z = zipfile.ZipFile(sys.argv[1]); t = sys.argv[2]
pts = np.load(io.BytesIO(z.read(t + "/translationPoints.npy")))
with open("transpoints", "w") as fh:
    fh.write("%d\n" % len(pts))
    for p in pts:
        fh.write(" %.3f  %.3f  %.3f\n" % (p[0], p[1], p[2]))
PY
SEQ=$(cat seq.txt)
P='Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0'
echo "binary md5 $(md5sum $BIN | cut -c1-10)  steps $STEPS"
for mode in flat coop; do
  if [ "$mode" = flat ]; then export ADCP_COOP=0; else export ADCP_COOP=1; fi
  t0=$(date +%s.%N)
  ADCP_SYCL_DEVICE=gpu timeout 1800 "$BIN" -t "$T.trg" "$SEQ" -r 1x$STEPS -p "$P" -s 700001 -o $mode.pdb > $mode.log 2>&1
  rc=$?
  t1=$(date +%s.%N)
  printf "%-5s rc=%d wall=%.1fs  %.0f steps/s\n" "$mode" $rc $(echo "$t1-$t0"|bc) $(echo "$STEPS/($t1-$t0)"|bc)
  grep -o "SYCL report:.*" $mode.log | sed 's/^/      /'
  grep -o "best target energy.*" $mode.log | sed 's/^/      /'
done
echo "--- output comparison ---"
grep -v '^outfile_name' flat.pdb | sha256sum
grep -v '^outfile_name' coop.pdb | sha256sum
if cmp -s <(grep -v '^outfile_name' flat.pdb) <(grep -v '^outfile_name' coop.pdb); then
  echo "PDB: IDENTICAL ($(wc -l < flat.pdb) lines)"
else
  echo "PDB: DIFFER"; diff <(grep -v outfile_name flat.pdb) <(grep -v outfile_name coop.pdb) | head -5
fi
