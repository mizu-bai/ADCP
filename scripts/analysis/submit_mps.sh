#!/bin/bash
set -u
BIN=${1:-$HOME/MetaNovas/bench_aot/g0/adcp_g0}
cat > $HOME/MetaNovas/scripts/mps.slurm <<'SLURM'
#!/bin/bash
#SBATCH -p gworkq
#SBATCH -w node-ada89x1-02
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:40:00
#SBATCH -o /home/jhli/MetaNovas/mps.out
bash /home/jhli/MetaNovas/ADCP-vibe/scripts/analysis/mps_throughput.sh $BIN
SLURM
/usr/local/slurm/bin/sbatch --job-name=mps $HOME/MetaNovas/scripts/mps.slurm
