#!/bin/bash
# Build the arm with the harness, then run the K sweep on the GPU.
set -u
cat > $HOME/MetaNovas/scripts/gpuk.slurm <<'SLURM'
#!/bin/bash
#SBATCH -p gworkq
#SBATCH -w node-ada89x1-02
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:40:00
#SBATCH -o /home/jhli/MetaNovas/gpuk.out
set -u
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
cd $HOME/MetaNovas/ADCP-vibe || exit 1
rm -f $HOME/MetaNovas/bench_aot/g7/source.md5 $HOME/MetaNovas/bench_aot/g7/adcp_g7 2>/dev/null
ADCP_EXTRA="-DADCP_STATS" bash scripts/sycl/acpp_build.sh cuda:sm_89 g7 2>&1 | tail -2
B=$HOME/MetaNovas/bench_aot/g7/adcp_g7
[ -x "$B" ] || { echo "BUILD FAILED"; exit 1; }
bash /home/jhli/MetaNovas/ADCP-vibe/scripts/analysis/gpu_k_sweep.sh "$B" 20000
SLURM
/usr/local/slurm/bin/sbatch --job-name=gpuk $HOME/MetaNovas/scripts/gpuk.slurm
