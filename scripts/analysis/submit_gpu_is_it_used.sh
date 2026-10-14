#!/bin/bash
set -u
cat > $HOME/MetaNovas/scripts/gpuused.slurm <<'SLURM'
#!/bin/bash
#SBATCH -p gworkq
#SBATCH -w node-ada89x1-02
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH -o /home/jhli/MetaNovas/gpuused.out
bash /home/jhli/MetaNovas/ADCP-vibe/scripts/analysis/gpu_is_it_used.sh
SLURM
/usr/local/slurm/bin/sbatch --job-name=gpuused $HOME/MetaNovas/scripts/gpuused.slurm
/usr/local/slurm/bin/squeue -u jhli -o "%.8i %.14j %.8T %.6M %R %b"
