#!/bin/bash
set -u
cat > $HOME/MetaNovas/scripts/vlibcache.slurm <<'SLURM'
#!/bin/bash
#SBATCH -p gworkq
#SBATCH -w node-ada89x1-02
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH -o /home/jhli/MetaNovas/vlibcache.out
bash /home/jhli/MetaNovas/ADCP-vibe/scripts/analysis/verify_lib_cache.sh
SLURM
/usr/local/slurm/bin/sbatch --job-name=vlibcache $HOME/MetaNovas/scripts/vlibcache.slurm
