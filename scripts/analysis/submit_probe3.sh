#!/bin/bash
set -u
cat > $HOME/MetaNovas/scripts/probe3.slurm <<'SLURM'
#!/bin/bash
#SBATCH -p workq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:40:00
#SBATCH -o /home/jhli/MetaNovas/probe3.out
bash /home/jhli/MetaNovas/ADCP-vibe/scripts/analysis/armprobe3.sh
SLURM
/usr/local/slurm/bin/sbatch --job-name=probe3 $HOME/MetaNovas/scripts/probe3.slurm
