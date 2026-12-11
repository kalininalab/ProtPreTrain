#!/bin/bash
# Pull a packed dataset (scripts/pack_data.py) into the page cache, then run the command. Training reads it at random,
# which is slow from the network filesystem and fast from RAM; request enough memory to hold it.
#
#   bash hpc/warm.sh <database name> <command...>
set -euo pipefail
db="${1:?usage: warm.sh <database name> <command...>}"
shift
# without offsets.npy (written last) training silently reads the slow HDF5 chunks
ls data/"$db"/processed*/packed/offsets.npy > /dev/null
start=$SECONDS
cat data/"$db"/processed*/packed/*.npy > /dev/null
echo "warmed $db in $((SECONDS - start))s"
exec "$@"
