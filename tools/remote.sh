#!/bin/sh
# Run a command on the desktop (ssh host "desktop") inside the sifem env, under a memory cap.
#   sh tools/remote.sh python checks/check_01_coax.py
#   MEM=8000M sh tools/remote.sh python checks/check_06_empty_guide.py
# Synchronisation is by git only (no rsync):
# 1. snapshot the working tree (tracked + untracked, minus .gitignore'd files, so never docs/) into a
#    commit made with a temporary index: the branch, the real index and HEAD are not touched;
# 2. push it to the desktop bare repo (desktop:rsc/si-fem.git) as refs/runs/<id>;
# 3. on the desktop, check it out as a git worktree of ~/si-fem-runner and run tools/desktop_run.sh there
#    (memory cap, default 4000M, single-threaded BLAS), which commits out/ and figures/ to refs/results/<id>;
# 4. fetch that commit, unpack the files of out/ and figures/ that the run created or changed, delete both refs.
# Concurrent runs are safe: each has its own id and worktree. Exit code is the remote command's.
# A run killed by the cap exits 137: shrink the problem.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 2
ID=$(date +%Y%m%d-%H%M%S)-$$
TMPIDX=$(mktemp)
trap 'rm -f "$TMPIDX"' EXIT
cp "$(git rev-parse --git-path index)" "$TMPIDX"
GIT_INDEX_FILE=$TMPIDX git add -A
TREE=$(GIT_INDEX_FILE=$TMPIDX git write-tree)
SNAP=$(git commit-tree "$TREE" -p HEAD -m "run snapshot $ID")
git push -q desktop "$SNAP:refs/runs/$ID" || exit 2
ssh desktop "cd ~/si-fem-runner && git fetch -q origin refs/runs/$ID && git worktree add -q --detach runs/$ID FETCH_HEAD && cd runs/$ID && MEM=${MEM:-4000M} sh tools/desktop_run.sh $ID $*"
rc=$?
# Private ref per run: FETCH_HEAD is shared by concurrent runs and must not be used.
if git fetch -q desktop "refs/results/$ID:refs/sifem-results/$ID" 2>/dev/null; then
  git archive "refs/sifem-results/$ID" | tar -x -C "$ROOT"   # only files the run created or changed (desktop_run.sh)
  git update-ref -d "refs/sifem-results/$ID"
fi
git push -q desktop --delete "refs/runs/$ID" "refs/results/$ID" 2>/dev/null
exit $rc
