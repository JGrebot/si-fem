#!/bin/sh
# Desktop side of tools/remote.sh; runs inside a fresh worktree ~/si-fem-runner/runs/<id>.
# Usage: sh tools/desktop_run.sh <id> <command...>
# Runs the command in the sifem env under tools/limit.sh, then commits out/ and figures/ (with a temporary
# index, out/ is force-added although git-ignored) and pushes them to the bare repo as refs/results/<id>.
# The worktree is removed afterwards.
set -u
ID=$1; shift
WT=$(pwd)
mkdir -p out figures
MARK=$(mktemp)
sleep 1   # file times have 1 s resolution on some filesystems: anything written by the run is strictly newer
PATH=$HOME/miniforge3/envs/sifem/bin:$PATH PYTHONPATH=$WT MPLBACKEND=Agg sh tools/limit.sh "$@"
rc=$?
# Only files the run created or modified come back: a concurrent or older snapshot must never overwrite newer
# files on the laptop with stale copies.
touch out/.keep
TMPIDX=$(mktemp)
GIT_INDEX_FILE=$TMPIDX git read-tree --empty
find out figures -type f \( -newer "$MARK" -o -name .keep \) -print0 | GIT_INDEX_FILE=$TMPIDX xargs -0 git add -f --
rm -f "$MARK"
TREE=$(GIT_INDEX_FILE=$TMPIDX git write-tree)
RES=$(git commit-tree "$TREE" -m "run results $ID (exit $rc)")
git push -q origin "$RES:refs/results/$ID"
rm -f "$TMPIDX"
cd "$HOME/si-fem-runner" && git worktree remove --force "$WT"
exit $rc
