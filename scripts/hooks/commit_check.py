#!/usr/bin/env python3
"""Claude Code PreToolUse hook (Bash): a soft check before committing compute.

Owner rule (docs/standing-rules.md, Prioritisation): before committing more
than ~1-2 hours of CI, GPU or CPU, name the expected value and the best
alternative. A command that starts such a commitment is denied once unless it
carries a marker comment:

    # commit-check: <expected Elo/value, rough hours, best alternative and why>

Commitments: merge-queue adds in a testing mode (not speedup / remove),
`ci.py sprt|ladder`, `gh workflow run`, starting NNUE training or a GPU job
script, long local game runs (fastchess with -sprt or -rounds >= 500,
spsa_local.py). Everything else passes silently. Fails open; no network.
"""
import json
import re
import sys

MARKER = re.compile(r"#\s*commit-check:\s*(.{20,})")
QUEUE_ADD = re.compile(r"queue\.py\s+add\s+(\S+)")
TEST_MODES = re.compile(r":(ltc|stc|nonreg|net-gate|ltc-gainer\S*|ladder)\b")
CI_RUN = re.compile(r"ci\.py\s+(sprt|ladder)\b")
GH_WORKFLOW = re.compile(r"\bgh\s+workflow\s+run\b")
TRAIN = re.compile(r"nnue-trainer\S*\s+train\b(?!\s+(-h|--help)\b)")
GPU_JOB = re.compile(r"(tmux\s+new-session|nohup|setsid)[^\n]*(gpu-jobs/|block\d*\.sh|gen\d+\w*\.sh)")
FASTCHESS = re.compile(r"\bfastchess\b")
ROUNDS = re.compile(r"-rounds\s+(\d+)")
SPSA = re.compile(r"\bpython3?\s+(-\S+\s+)*\S*spsa_local\.py\b")


def commitment(cmd):
    """A short description of the commitment `cmd` starts, or None."""
    for m in QUEUE_ADD.finditer(cmd):
        if TEST_MODES.search(m.group(1)):
            return f"merge-queue test ({m.group(1)})"
    if CI_RUN.search(cmd):
        return "CI SPRT/ladder"
    if GH_WORKFLOW.search(cmd):
        return "GitHub workflow run"
    if TRAIN.search(cmd):
        return "NNUE training"
    if GPU_JOB.search(cmd):
        return "GPU job script"
    if FASTCHESS.search(cmd):
        rounds = [int(r) for r in ROUNDS.findall(cmd)]
        if "-sprt" in cmd or any(r >= 500 for r in rounds):
            return "long local game run"
    if SPSA.search(cmd):
        return "SPSA run"
    return None


def main():
    try:
        data = json.load(sys.stdin)
        if data.get("tool_name") != "Bash":
            return
        cmd = (data.get("tool_input") or {}).get("command") or ""
        what = commitment(cmd)
        if not what or MARKER.search(cmd):
            return
        reason = (f"Commitment check ({what}): this starts more than ~1-2 h of CI/GPU/CPU. "
                  "Add a comment line `# commit-check: <expected Elo/value, rough hours, "
                  "best alternative and why this beats it>` to the command and retry "
                  "(docs/standing-rules.md, Prioritisation).")
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason}}))
    except Exception:
        return  # fail open


if __name__ == "__main__":
    main()
