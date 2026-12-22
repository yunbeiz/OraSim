#!/usr/bin/env bash
# Keep a training run alive: start it, and continue it from its last checkpoint whenever it stops early.
#   bash tools/supervise.sh <run name> <command ...>        (inside tmux)
# The command must continue by itself when RESUME=1 is set. Gives up after 5 failures without a new checkpoint.
source "$(dirname "$0")/../setup/env.sh"
RUN=$1; shift
DIR=$ORA_ROOT/runs/$RUN LOG=$ORA_ROOT/logs/$RUN.log EVENTS=$ORA_ROOT/logs/$RUN.events
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$EVENTS"; }
fails=0 before=none
while true; do
  last=$(readlink -f "$DIR/checkpoints/last" 2>/dev/null || true)
  if [ -n "$last" ] && [ -d "$last" ]; then export RESUME=1; else
    export RESUME=0; [ -d "$DIR" ] && mv "$DIR" "$DIR.failed.$(date +%s)"; fi
  note "start (resume=$RESUME ${last:-from scratch}) commit $(git -C "$REPO" rev-parse --short HEAD)"
  "$@" >> "$LOG" 2>&1; code=$?
  if [ $code = 0 ]; then note "finished"; exit 0; fi
  now=$(readlink -f "$DIR/checkpoints/last" 2>/dev/null || echo none)
  if [ "$now" = "$before" ]; then fails=$((fails + 1)); else fails=1; fi; before=$now
  note "exit code $code (failure $fails at $now)"
  [ $fails -ge 5 ] && note "giving up" && exit 1
  sleep 60
done
