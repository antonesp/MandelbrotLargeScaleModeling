#!/bin/bash
#BSUB -J memory_copy_3nodes
#BSUB -q hpcintro
#BSUB -W 00:40
#BSUB -n 72
#BSUB -R "span[ptile=24]"
#BSUB -R "rusage[mem=2GB]"

# These directories must exist before submitting.
#BSUB -o Anton/Output/memory_copy_3nodes_%J.out
#BSUB -e Anton/Errors/memory_copy_3nodes_%J.err

module load matplotlib/3.10.8-numpy-2.4.1-python-3.14.2
module load mpi4py/4.1.1-python-3.14.2-openmpi-5.0.9

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

EXPECTED_NODES=3
CSV="Anton/Results/memory_copy_3nodes.csv"

echo "active_sockets,cores_per_socket,total_ranks,median_bandwidth_GBs" > "$CSV"

# Get each allocated host once.
mapfile -t HOSTS < <(printf "%s\n" $LSB_HOSTS | awk '!seen[$0]++')

if [ "${#HOSTS[@]}" -ne "$EXPECTED_NODES" ]; then
    echo "Expected $EXPECTED_NODES node(s), but found ${#HOSTS[@]}:"
    printf "  %s\n" "${HOSTS[@]}"
    exit 1
fi

echo "Allocated hosts:"
printf "  %s\n" "${HOSTS[@]}"
echo


make_rankfile()
{
    local sockets=$1
    local cores_per_socket=$2
    local rankfile=$3

    : > "$rankfile"
    local rank=0

    # Put the same number of ranks on every active socket.
    # Socket numbering:
    #   socket 0,1 -> node 0
    #   socket 2,3 -> node 1
    #   socket 4,5 -> node 2
    for ((core=0; core<cores_per_socket; core++))
    do
        for ((socket=0; socket<sockets; socket++))
        do
            node_index=$((socket / 2))
            package=$((socket % 2))
            host="${HOSTS[$node_index]}"

            echo "rank ${rank}=${host} slot=${package}:${core}" >> "$rankfile"
            rank=$((rank + 1))
        done
    done
}


run_test()
{
    local sockets=$1
    local cores_per_socket=$2
    local ranks=$((sockets * cores_per_socket))
    local rankfile="Anton/Results/rankfile_${LSB_JOBID}_${sockets}_${cores_per_socket}.txt"

    make_rankfile "$sockets" "$cores_per_socket" "$rankfile"

    echo "============================================================"
    echo "Active sockets:    $sockets"
    echo "Cores per socket:  $cores_per_socket"
    echo "Total MPI ranks:   $ranks"
    echo "============================================================"

    OUTPUT=$(mpirun \
        --report-bindings \
        --map-by "rankfile:file=${rankfile}" \
        -np "$ranks" \
        python3 Anton/memory_copy_bandwidth.py)

    STATUS=$?
    echo "$OUTPUT"

    if [ "$STATUS" -ne 0 ]; then
        echo "Benchmark failed with exit status $STATUS"
        exit "$STATUS"
    fi

    BW=$(echo "$OUTPUT" | awk '/Median bandwidth:/ {print $3}' | tail -1)

    if [ -z "$BW" ]; then
        echo "Could not extract median bandwidth."
        exit 1
    fi

    echo "${sockets},${cores_per_socket},${ranks},${BW}" >> "$CSV"
    rm -f "$rankfile"

    echo
}


for SOCKETS in 5 6
do
    for CORES_PER_SOCKET in 1 2 3 4 5 6 7 8 9 10 11 12
    do
        run_test "$SOCKETS" "$CORES_PER_SOCKET"
    done
done

echo "============================================================"
echo "Finished."
echo "Results saved to: $CSV"
echo "============================================================"
cat "$CSV"
