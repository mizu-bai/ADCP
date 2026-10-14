#!/bin/bash
set -u
run() {   # $1 = label, rest = #SBATCH lines
	local label=$1; shift
	{
		echo "#!/bin/bash"
		echo "#SBATCH -p gworkq"
		echo "#SBATCH -w node-ada89x1-02"
		echo "#SBATCH --nodes=1"
		for l in "$@"; do echo "#SBATCH $l"; done
		echo "#SBATCH --time=00:05:00"
		echo "#SBATCH -o /home/jhli/MetaNovas/cpuprobe_$label.out"
		echo "echo '--- $label ---'"
		echo "bash /home/jhli/MetaNovas/ADCP-vibe/scripts/analysis/cpu_probe.sh"
	} > $HOME/MetaNovas/scripts/cpuprobe_$label.slurm
	/usr/local/slurm/bin/sbatch --job-name=cpuprobe-$label $HOME/MetaNovas/scripts/cpuprobe_$label.slurm
}
run A "--ntasks-per-node=1 --cpus-per-task=32 --exclusive --mem=0"
run B "--ntasks-per-node=32 --cpus-per-task=1 --exclusive --mem=0"
