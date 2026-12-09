#!/usr/bin/env bash
#
# Stage a frozen copy of the GARNET working tree for a batch of cluster jobs
# and record which source state it is. Called by the slurm/stage_and_submit_*
# scripts; run on a Merlin login node:
#
#   stage_repo=$(bash slurm/stage_repo.sh NAME)
#
# Copies the working tree (committed or not) to
#   /data/scratch/shared/poncet_m/garnet-stage-NAME/repo
# without .git, .claude*, claude-memory, literature, dist, envs, results and
# caches, and writes PROVENANCE.txt (git rev-parse HEAD, git status --short,
# git diff --stat) into the staged copy and into results/NAME/ of the project.
# Prints the staged repository path on stdout (everything else goes to stderr).
#
# Overrides: GARNET_SRC_ROOT (default /data/user/poncet_m/GARNET),
# GARNET_STAGE_ROOT (default /data/scratch/shared/poncet_m).

set -euo pipefail

name="${1:?usage: stage_repo.sh NAME}"
src_root="${GARNET_SRC_ROOT:-/data/user/poncet_m/GARNET}"
stage="${GARNET_STAGE_ROOT:-/data/scratch/shared/poncet_m}/garnet-stage-$name/repo"
results="$src_root/results/$name"

mkdir -p "$stage" "$results"
rsync --archive --delete \
    --exclude .git --exclude '.claude*' --exclude .agents --exclude .codex \
    --exclude claude-memory --exclude literature --exclude dist --exclude envs \
    --exclude results --exclude __pycache__ --exclude .pytest_cache \
    "$src_root/" "$stage/" >&2

# .git is not staged, so record exactly which source state the jobs run.
{
    printf 'staged: %s by %s on %s\n' "$(date -Is)" "$(id -un)" "$(hostname)"
    printf 'source: %s\nstage: %s\n' "$src_root" "$stage"
    printf 'HEAD: %s\n' "$(git -C "$src_root" rev-parse HEAD)"
    git -C "$src_root" log -1 --format='commit: %H %ad %s' --date=iso
    printf '\n# git status --short\n'
    git -C "$src_root" status --short
    printf '\n# git diff --stat HEAD\n'
    git -C "$src_root" diff --stat HEAD
} >"$stage/PROVENANCE.txt" 2>&1
cp "$stage/PROVENANCE.txt" "$results/PROVENANCE.txt"
printf '%s\n' "$stage"
