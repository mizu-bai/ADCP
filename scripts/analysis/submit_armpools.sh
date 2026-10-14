#!/bin/bash
# Thirty pools for each CPU arm, one pool per job, one job per node, on the same
# thirty seed bases.  The fp32 arm is the measurement; the fp64 arm is the
# control that supplies the decision counters (the stored pools predate them) and
# that must reproduce the stored pools bit for bit.
set -u
S=$HOME/MetaNovas/scripts
i=0
for sb in $(seq 700000 10000 990000); do
	i=$((i + 1))
	node=$(printf "node%02d" "$(( (i - 1) % 10 + 1 ))")
	for arm in fp32maps fp64stats; do
		tag=$(printf "%s_%s" "$arm" "$sb")
		job=$S/pa_$tag.slurm
		{
			echo "#!/bin/bash"
			echo "#SBATCH -p workq"
			echo "#SBATCH -w $node"
			echo "#SBATCH --nodes=1"
			echo "#SBATCH --ntasks-per-node=32"
			echo "#SBATCH --cpus-per-task=1"
			echo "#SBATCH --time=00:40:00"
			echo "#SBATCH -o /home/jhli/MetaNovas/pa_$tag.out"
			case $arm in
			fp32maps) md5=33b3304aff ;;
			fp64stats) md5=1e9c387e0b ;;
			esac
			echo "export ADCP_SUITE=/home/jhli/MetaNovas/suites/$arm"
			echo "export ADCP_EXPECT_MD5=$md5"
			# the repo copy is the single source of truth; the installed copy under
			# ~/MetaNovas/scripts drifted from it and silently ran the wrong engine
			echo "bash /home/jhli/MetaNovas/ADCP-vibe/scripts/sycl/poolcheck.sh $tag $sb"
		} > "$job"
		/usr/local/slurm/bin/sbatch --job-name="pa-$arm-$sb" "$job" > /dev/null
	done
done
sleep 12
echo "submitted $((i * 2)) jobs"
/usr/local/slurm/bin/squeue -u jhli -h -o "%T" | sort | uniq -c
