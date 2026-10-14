#!/bin/bash
set -u
cat > $HOME/MetaNovas/scripts/mpsg5.slurm <<'SLURM'
#!/bin/bash
#SBATCH -p gworkq
#SBATCH -w node-ada89x1-02
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:40:00
#SBATCH -o /home/jhli/MetaNovas/mpsg5.out
bash /home/jhli/MetaNovas/ADCP-vibe/scripts/analysis/mps_throughput.sh /home/jhli/MetaNovas/bench_aot/g5/adcp_g5
SLURM
/usr/local/slurm/bin/sbatch --job-name=mpsg5 $HOME/MetaNovas/scripts/mpsg5.slurm
