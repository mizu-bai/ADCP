#!/bin/bash
# Submit the thirty Track-B pools for one arm.
#
#   submit_a1_pools.sh <arm> <engine> [gpu]
#
# CPU nodes for the control arm (that is where the stored baseline ran), the GPU
# node for the device arm, which needs ADCP_SYCL_DEVICE=gpu and ADCP_MC_DEVICE=1
# -- and a device assertion, or a job without them measures the CPU and says
# nothing about the port.
set -u
ARM=${1:?usage: submit_a1_pools.sh <arm> <engine> [gpu]}
ENGINE=${2:?}
WHERE=${3:-cpu}
bash "$HOME/MetaNovas/ADCP-vibe/scripts/analysis/install_suite_arm.sh" "$ARM" "$ENGINE" || exit 1
MD5=$(md5sum "$ENGINE" | cut -c1-10)
i=0
for sb in $(seq 700000 10000 990000); do
	i=$((i + 1))
	tag=${ARM}_$sb
	if [ "$WHERE" = gpu ]; then
		node=node-ada89x1-02
		res="#SBATCH --gres=gpu:1"
		cpus=16
		env="export ADCP_SYCL_DEVICE=gpu; export ADCP_MC_DEVICE=1"
	elif [ "$WHERE" = omp ]; then
		case $(( (i - 1) % 3 )) in
		0) node=$(printf "node%02d" "$(( 13 + (i / 3) % 4 ))") ; cpus=96 ;;
		1) node=$(printf "node%02d" "$(( 17 + (i / 3) % 8 ))") ; cpus=40 ;;
		2) node=$(printf "node%02d" "$((  1 + (i / 3) % 10 ))") ; cpus=32 ;;
		esac
		res=""
		env="export LD_LIBRARY_PATH=\$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:\${LD_LIBRARY_PATH:-}; export ADCP_SYCL_DEVICE=cpu; export ADCP_MC_DEVICE=1"
	else
		case $(( (i - 1) % 3 )) in
		0) node=$(printf "node%02d" "$(( 13 + (i / 3) % 4 ))") ; cpus=96 ;;
		1) node=$(printf "node%02d" "$(( 17 + (i / 3) % 8 ))") ; cpus=40 ;;
		2) node=$(printf "node%02d" "$((  1 + (i / 3) % 10 ))") ; cpus=32 ;;
		esac
		res=""
		env=":"
	fi
	{
		echo "#!/bin/bash"
		echo "#SBATCH -p workq"
		echo "#SBATCH -w $node"
		echo "$res"
		echo "#SBATCH --nodes=1"
		echo "#SBATCH --ntasks-per-node=$cpus"
		echo "#SBATCH --cpus-per-task=1"
		echo "#SBATCH --time=04:00:00"
		echo "#SBATCH -o /home/jhli/MetaNovas/pa_$tag.out"
		echo "export ADCP_SUITE=/home/jhli/MetaNovas/suites/$ARM"
		echo "export ADCP_EXPECT_MD5=$MD5"
		echo "$env"
		echo "bash /home/jhli/MetaNovas/ADCP-vibe/scripts/sycl/poolcheck.sh $tag $sb"
	} > /home/jhli/MetaNovas/scripts/pa_$tag.slurm
	if [ "$WHERE" = gpu ]; then
		# the GPU arm's pools go to the gworkq partition
		sed -i 's/#SBATCH -p workq/#SBATCH -p gworkq/' /home/jhli/MetaNovas/scripts/pa_$tag.slurm
	fi
	/usr/local/slurm/bin/sbatch --job-name="a1-$ARM-$sb" /home/jhli/MetaNovas/scripts/pa_$tag.slurm > /dev/null
done
echo "submitted $i pools for $ARM (engine $MD5, $WHERE)"
/usr/local/slurm/bin/squeue -h -u jhli -o "%T" | sort | uniq -c
