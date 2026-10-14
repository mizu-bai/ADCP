#!/bin/bash
# Thirty pools with the level-1b arm, same seed bases as the baseline and the
# level-1a arm, one pool per job on one node.
set -u
bash /home/jhli/MetaNovas/ADCP-vibe/scripts/analysis/install_1b_suite.sh
i=0
for sb in $(seq 700000 10000 990000); do
	i=$((i + 1))
	# every CPU node the cluster offers, with the allocation each type wants:
	# node13-16 are 48 cores/96 threads, node17-24 are 20 cores/40 threads, and
	# node01-10 are 32 cores/64 threads (docs/throughput.md 2.2)
	case $(( (i - 1) % 3 )) in
	0) node=$(printf "node%02d" "$(( 13 + (i / 3) % 4 ))") ; cpus=96 ;;
	1) node=$(printf "node%02d" "$(( 17 + (i / 3) % 8 ))") ; cpus=40 ;;
	2) node=$(printf "node%02d" "$((  1 + (i / 3) % 10 ))") ; cpus=32 ;;
	esac)
	tag=fp32ge_$sb
	{
		echo "#!/bin/bash"
		echo "#SBATCH -p workq"
		echo "#SBATCH -w $node"
		echo "#SBATCH --nodes=1"
		echo "#SBATCH --ntasks-per-node=$cpus"
		echo "#SBATCH --cpus-per-task=1"
		echo "#SBATCH --time=00:40:00"
		echo "#SBATCH -o /home/jhli/MetaNovas/pa_$tag.out"
		echo "export ADCP_SUITE=/home/jhli/MetaNovas/suites/fp32ge"
		echo "export ADCP_EXPECT_MD5=$(md5sum $HOME/MetaNovas/ADCP-vibe/adcp_c2 | cut -c1-10)"
		echo "bash /home/jhli/MetaNovas/ADCP-vibe/scripts/sycl/poolcheck.sh $tag $sb"
	} > /home/jhli/MetaNovas/scripts/pa_$tag.slurm
	/usr/local/slurm/bin/sbatch --job-name="pa-1b-$sb" /home/jhli/MetaNovas/scripts/pa_$tag.slurm > /dev/null
done
echo "submitted $i level-1b pools"
/usr/local/slurm/bin/squeue -h -u jhli -o "%T" | sort | uniq -c
