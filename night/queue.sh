#!/bin/bash
# Job queue: runs lines of queue.txt ("<minutes> name args...") one after another; append lines any time. Results -> results.txt
cd "$(dirname "$(readlink -f "$0")")"; touch queue.txt results.txt
while true; do
  line=$(head -1 queue.txt); [ -z "$line" ] && { sleep 2; continue; }
  sed -i 1d queue.txt; set -- $line; M=$1; shift
  BF16=1 BASE="$(cat base.txt)" ./ab.sh $M "$*" >> results.txt 2>&1
done
