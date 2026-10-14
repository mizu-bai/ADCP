#!/bin/bash
# flat vs cooperative vs chain (stage 3), same binary, same seed, outputs
# compared byte for byte against each other and against the flat run.
set -u
BIN=$1; STEPS=${2:-20000}
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
T=3NJG
D=$HOME/MetaNovas/s3a-chain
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
run() {
  local tag=$1; shift
  local t0 t1 rc
  t0=$(date +%s.%N)
  env ADCP_SYCL_DEVICE=gpu "$@" timeout 1800 "$BIN" -t "$T.trg" "$SEQ" -r 1x$STEPS -p "$P" -s 700001 -o $tag.pdb > $tag.log 2>&1
  rc=$?
  t1=$(date +%s.%N)
  printf "%-9s rc=%d wall=%6.1fs %6.0f steps/s  %s\n" "$tag" $rc \
     $(echo "$t1-$t0"|bc) $(echo "$STEPS/($t1-$t0)"|bc) "$(grep -o 'SYCL report:.*' $tag.log | tr '\n' ' ')"
}
run flat ADCP_COOP=0
run coop ADCP_COOP=1 ADCP_CLASH_F32=1
run chain ADCP_CHAIN=1 ADCP_CLASH_F32=0
run chainf32 ADCP_CHAIN=1 ADCP_CLASH_F32=1
echo "--- outputs against the flat run ---"
REF=$(grep -v '^outfile_name' flat.pdb | sha256sum | cut -d' ' -f1)
echo "  flat      $REF"
for f in coop chain chainf32; do
  h=$(grep -v '^outfile_name' $f.pdb | sha256sum | cut -d' ' -f1)
  [ "$h" = "$REF" ] && echo "  $f IDENTICAL to flat" || echo "  $f DIFFERS from flat ($h)"
done
echo "--- against the 4090 baseline f8686894420803bd8c1494909c2269cb9301667765444189a81c33843c82afbf ---"
[ "$REF" = "f8686894420803bd8c1494909c2269cb9301667765444189a81c33843c82afbf" ] \
  && echo "  flat reproduces the pre-change binary" || echo "  flat DOES NOT reproduce the baseline"
