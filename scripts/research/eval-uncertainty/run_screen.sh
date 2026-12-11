#!/bin/bash
# two lanes, nice 19, one engine thread each
cd ~/agent-runs/uncert; E=~/agent-runs/uncert/target-eng/release/rustfish
K="UncRfpK=@,UncFutK=@,UncPcK=@"
arm() { python3 -I screen.py $E screen.fens res.jsonl "$1" "$2" "$3" "$4"; }
lane1() { for m in "nodes 500000" "depth 12"; do arm base "" $m; arm unc1024 "${K//@/1024}" $m; arm dummy1024 "${K//@/1024},UncDummy=1" $m; done; }
lane2() { for m in "nodes 500000" "depth 12"; do arm unc512 "${K//@/512}" $m; arm neg1024 "${K//@/-1024}" $m; done; }
lane1 > lane1.log 2>&1 & lane2 > lane2.log 2>&1 & wait; echo DONE > screen.done
