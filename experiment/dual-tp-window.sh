#!/bin/bash
# One-shot dual-TP experiment window.
#
# The LLM serving the dev agent runs on the same two B70s (b70-launcher engines on 8081/8082),
# so testing ArcAngel requires taking those engines down. This script does the whole cycle
# unattended:
#
#   1. b70 stop --all                      (frees both B70s)
#   2. Phase A: ArcAngel with the real service config (1M ctx, TP=2 EVENT mode, DFlash2),
#      one small + one bigger request; liveness checked around each.
#   3. Phase B (only if A failed): same config but ARCANGEL_TP_MODE=host.
#   4. Collect logs + new dmesg lines.
#   5. Unconditionally restart the LLM (launch-qwen38-27b.sh) and wait for the gateway.
#
# Every phase is time-boxed. Output: /tmp/arcangel-experiment.log (+ per-phase server logs).
set -u
export PATH=/home/paul/.local/bin:$PATH
LOG=/tmp/arcangel-experiment.log
PORT=8093
ARC=/home/paul/arcangel
: > "$LOG"
say() { echo "=== $* ===" | tee -a "$LOG"; }

say "WINDOW START $(date)"

say "dmesg mark"
DMARK=$(sudo dmesg 2>/dev/null | wc -l)
echo "dmesg lines at start: $DMARK" | tee -a "$LOG"

say "b70 stop --all"
timeout 180 b70 stop --all 2>&1 | tee -a "$LOG"
echo "stop rc=${PIPESTATUS[0]}" | tee -a "$LOG"
systemctl --user stop arcangel 2>/dev/null || true

say "wait for render nodes to free (<=60s)"
freed=0
for i in $(seq 1 60); do
  if [ "$(sudo lsof /dev/dri/renderD129 /dev/dri/renderD130 2>/dev/null | grep -vc '^COMMAND')" = 0 ]; then
    freed=1; echo "nodes free after ${i}s" | tee -a "$LOG"; break
  fi
  sleep 1
done
[ "$freed" = 1 ] || echo "WARNING: render nodes still busy after 60s" | tee -a "$LOG"

MODEL=""
ask() { # max_tokens
  local mt=$1
  curl -sf --max-time 120 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to $mt slowly.\"}],\"max_tokens\":$mt}" \
    2>&1 | head -c 800
}

# run_phase NAME [ENV=VAL ...]  -> sets PHASE_RESULT to UP_OK|UP_DEAD|BUSY|STARTFAIL
run_phase() {
  local name=$1; shift
  local fl=/tmp/arcangel-w-$name.log
  say "PHASE $name: start server ($*)"
  ( cd "$ARC" && env ARCANGEL_PORT=$PORT "$@" nohup ./server/run.sh > "$fl" 2>&1 & )
  sleep 3
  local up=0
  for i in $(seq 1 240); do
    if grep -q 'not enough free' "$fl" 2>/dev/null; then PHASE_RESULT=BUSY; return; fi
    if grep -q 'listening' "$fl" 2>/dev/null; then up=1; break; fi
    if grep -q 'Abort was called' "$fl" 2>/dev/null; then PHASE_RESULT=STARTFAIL; return; fi
    [ -n "$(pgrep -f inkling_server.py)" ] || { PHASE_RESULT=STARTFAIL; return; }
    sleep 1
  done
  [ "$up" = 1 ] || { PHASE_RESULT=STARTFAIL; return; }

  MODEL=$(curl -s --max-time 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"$/\1/')
  MODEL=${MODEL:-inkling}
  echo "model: $MODEL" | tee -a "$LOG"

  sleep 10
  if [ -z "$(pgrep -f inkling_server.py)" ]; then
    echo "PHASE $name: DEAD 10s after listening (no request sent)" | tee -a "$LOG"
    PHASE_RESULT=UP_DEAD; return
  fi
  echo "PHASE $name: alive after idle, request 16 tokens:" | tee -a "$LOG"
  ask 16 | tee -a "$LOG"
  sleep 10
  if [ -z "$(pgrep -f inkling_server.py)" ]; then
    echo "PHASE $name: DEAD after first request" | tee -a "$LOG"
    PHASE_RESULT=UP_DEAD; return
  fi
  echo "PHASE $name: request 256 tokens:" | tee -a "$LOG"
  t0=$(date +%s)
  ask 256 | tee -a "$LOG"
  echo " (took $(( $(date +%s) - t0 ))s)" | tee -a "$LOG"
  sleep 10
  if [ -z "$(pgrep -f inkling_server.py)" ]; then
    echo "PHASE $name: DEAD after second request" | tee -a "$LOG"
    PHASE_RESULT=UP_DEAD; return
  fi
  echo "PHASE $name: SURVIVED" | tee -a "$LOG"
  PHASE_RESULT=UP_OK
}

kill_server() {
  pkill -f 'inkling_server.py' 2>/dev/null
  for i in $(seq 1 30); do
    [ -z "$(pgrep -f inkling_server.py)" ] && return
    sleep 1
  done
  pkill -9 -f 'inkling_server.py' 2>/dev/null
  sleep 3
}

PHASE_RESULT=STARTFAIL
run_phase A
echo "phase A result: $PHASE_RESULT" | tee -a "$LOG"
kill_server

if [ "$PHASE_RESULT" = UP_DEAD ] || [ "$PHASE_RESULT" = STARTFAIL ]; then
  say "wait for render nodes to free before phase B"
  for i in $(seq 1 60); do
    [ "$(sudo lsof /dev/dri/renderD129 /dev/dri/renderD130 2>/dev/null | grep -vc '^COMMAND')" = 0 ] && break
    sleep 1
  done
  PHASE_RESULT=STARTFAIL
  run_phase B ARCANGEL_TP_MODE=host
  echo "phase B result: $PHASE_RESULT" | tee -a "$LOG"
  kill_server
else
  say "phase B skipped (phase A succeeded)"
fi

say "collect"
for f in /tmp/arcangel-w-A.log /tmp/arcangel-w-B.log; do
  [ -f "$f" ] || continue
  echo "--- $f (last 25 lines) ---" | tee -a "$LOG"
  tail -25 "$f" | tee -a "$LOG"
done
echo "--- dmesg since window start ---" | tee -a "$LOG"
sudo dmesg 2>/dev/null | tail -n +"$((DMARK + 1))" | tee -a "$LOG" | head -40
b70 status 2>&1 | tee -a "$LOG" | head -14

say "RESTART LLM (unconditional)"
nohup bash /home/paul/b70-launcher/launch-qwen38-27b.sh > /tmp/b70-restart.log 2>&1 &
up=0
for i in $(seq 1 360); do
  if curl -sf --max-time 5 http://127.0.0.1:7570/gw/pi/8082/v1/models >/dev/null 2>&1; then
    up=1; echo "LLM UP after ~$((i * 2))s" | tee -a "$LOG"; break
  fi
  sleep 2
done
if [ "$up" = 1 ]; then
  say "WINDOW END OK $(date)"
else
  echo "CRITICAL: LLM NOT UP after 12 min of polling; check b70 status /tmp/b70-restart.log and engine logs" | tee -a "$LOG"
  b70 status 2>&1 | tee -a "$LOG" | head -14
  say "WINDOW END (LLM DOWN)"
fi
