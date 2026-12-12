#!/bin/bash
# Chain: coarse scan -> candidates -> 1M refine -> final mistakes -> probe.
# Usage: pipeline.sh <tag> [first]   (expects work/g<tag>.jsonl; finished steps are reused)
#   first: probe only each game's first (decisive) mistake
# Env: SF, OURS, PEER, W (workers, default 3), SCRIPTS
set -e
tag=$1
mode=${2:-all}
W=${W:-3}
S=${SCRIPTS:-scripts}
[ -f work/scan$tag.done ] || { python3 $S/scan.py --engine "$SF" --nodes 250000 --workers $W work/g$tag.jsonl work/scan$tag.jsonl; touch work/scan$tag.done; }
python3 $S/mistakes.py candidates work/g$tag.jsonl work/scan$tag.jsonl work/pos$tag.json
[ -f work/ref$tag.done ] || { python3 $S/scan.py --engine "$SF" --nodes 1000000 --workers $W --positions work/pos$tag.json work/g$tag.jsonl work/ref$tag.jsonl; touch work/ref$tag.done; }
python3 $S/mistakes.py final work/g$tag.jsonl work/scan$tag.jsonl work/ref$tag.jsonl work/m$tag.jsonl work/s$tag.jsonl
in=work/m$tag.jsonl
if [ "$mode" = first ]; then grep '"first": true' work/m$tag.jsonl > work/m$tag.first.jsonl; in=work/m$tag.first.jsonl; fi
python3 $S/probe.py --ours "$OURS" --peer "$PEER" --ref "$SF" --workers $W $in work/probe$tag.jsonl
echo PIPELINE_DONE $tag
