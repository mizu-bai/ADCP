#!/bin/bash
set -u
cat > $HOME/MetaNovas/scripts/cpucost.slurm <<'SLURM'
#!/bin/bash
#SBATCH -p gworkq
#SBATCH -w node-ada89x1-02
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH -o /home/jhli/MetaNovas/cpucost.out
bash /home/jhli/MetaNovas/ADCP-vibe/scripts/analysis/cpu_cost_of_waiting.sh
SLURM
/usr/local/slurm/bin/sbatch --job-name=cpucost $HOME/MetaNovas/scripts/cpucost.slurm
