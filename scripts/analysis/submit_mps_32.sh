#!/bin/bash
# One point, on a node this job owns: 32 replica processes, the node's full
# logical core count, nothing else scheduled on it.
set -u
cat > $HOME/MetaNovas/scripts/mps32.slurm <<'SLURM'
#!/bin/bash
#SBATCH -p gworkq
#SBATCH -w node-ada89x1-02
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH -o /home/jhli/MetaNovas/mps32.out
bash /home/jhli/MetaNovas/ADCP-vibe/scripts/analysis/mps_throughput.sh \
     /home/jhli/MetaNovas/bench_aot/g5/adcp_g5 20000 "32"
SLURM
/usr/local/slurm/bin/sbatch --job-name=mps32 $HOME/MetaNovas/scripts/mps32.slurm
