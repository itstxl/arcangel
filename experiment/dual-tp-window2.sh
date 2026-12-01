#!/bin/bash
# One-shot dual-TP experiment window, v2. Controlled traffic: ArcAngel always listens on $PORT (8093)
# via per-phase config files, so the only requests are the ones this script sends (the LLM gateway on
# 7570->8082 never sees it).
#
#   1. b70 stop --all
#   2. A1: full real config (SPEC=copy + DFlash2, TP=2 EVENT) + requests 16/256
#   3. A2 (if A1 crashed): EVENT, spec+DFlash2 off
#   4. A3 (if A2 crashed): EVENT, both shards on one card (0,0)
#   5. B: HOST mode, full real config + requests (the fallback path; measure tok/s)
#   6. collect logs + new dmesg
#   7. unconditionally restart the LLM, wait for the gateway
#
# Log: /tmp/arcangel-experiment2.log (+ /tmp/arcangel-w2-<phase>.log per phase)
set -u
export PATH=/home/paul/.local/bin:$PATH
LOG=/tmp/arcangel-experiment2.log
PORT=8081
ARC=/home/paul/arcangel
BASE=~/.config/arcangel/arcangel.env
LLM_UP() { curl -sf --max-time 5 http://127.0.0.1:7570/gw/pi/8082/v1/models >/dev/null 2>&1; }
LLM_RESTARTED=0
restart_llm() {
  [ "$LLM_RESTARTED" = 1 ] && return
  LLM_RESTARTED=1
  nohup bash /home/paul/b70-launcher/launch-qwen38-27b.sh > /tmp/b70-restart-trap.log 2>&1 &
}
# safety net: no matter how this script dies, the LLM must come back
on_exit() {
  rc=$?
  if ! LLM_UP; then
    echo "TRAP: LLM not up on script exit (rc=$rc) - restarting" | tee -a "$LOG"
    restart_llm
    for i in $(seq 1 60); do LLM_UP && { echo "TRAP: LLM back after ~$((i*2))s" | tee -a "$LOG"; break; }; sleep 2; done
  fi
  exit $rc
}
trap on_exit EXIT
: > "$LOG"
say() { echo "=== $* ===" | tee -a "$LOG"; }

say "WINDOW START $(date)"
DMARK=$(sudo dmesg 2>/dev/null | wc -l)
echo "dmesg lines at start: $DMARK" | tee -a "$LOG"

say "b70 stop --all"
timeout 180 b70 stop --all 2>&1 | tee -a "$LOG"
echo "stop rc=${PIPESTATUS[0]}" | tee -a "$LOG"
systemctl --user stop arcangel 2>/dev/null || true
sleep 10
vram() { sudo cat /sys/kernel/debug/dri/0000:04:00.0/tile0/vram_mm 2>/dev/null | head -2 | tr '\n' ' '; }
vram_free() { # $1=pci: e.g. 0000:04:00.0 -> free MiB on that card
  sudo cat "/sys/kernel/debug/dri/$1/tile0/vram_mm" 2>/dev/null \
    | awk '/chunk_size:/{ for(i=1;i<=NF;i++) if($i == "free:") { print $(i+1); exit } }' \
    | grep -oE '[0-9]+' | head -1
}
# cards must be free before a phase: wait until both show >20000 MiB free (or 120s give up)
wait_cards_free() {
  local ok=0
  for i in $(seq 1 120); do
    local f1=$(vram_free 0000:04:00.0) f2=$(vram_free 0000:09:00.0)
    [ "${f1:-0}" -gt 20000 ] && [ "${f2:-0}" -gt 20000 ] && { ok=1; break; }
    sleep 2
  done
  [ "$ok" = 1 ] || { echo "WARNING: cards not free (f1=${f1:-?} f2=${f2:-?} MiB)" | tee -a "$LOG"; return 1; }
  echo "cards free (f1=${f1}MiB f2=${f2}MiB)" | tee -a "$LOG"
}
# ArcAngel liveness: covers both the run.sh bootstrap and the final python process
alive() { pgrep -f 'inkling_server\.py|server/run\.sh' >/dev/null 2>&1; }
echo "VRAM card1: $(vram)" | tee -a "$LOG"

# conf for a phase: $1=name $2=SPEC value ("copy" or empty) $3=DFLASH2 value $4=TP_DEVS (optional)
mkconf() {
  sed -e "s|^ARCANGEL_PORT=.*|ARCANGEL_PORT=$PORT|" \
      -e "s|^ARCANGEL_SPEC=.*|ARCANGEL_SPEC=$2|" \
      -e "s|^ARCANGEL_DFLASH2=.*|ARCANGEL_DFLASH2=$3|" \
      "$BASE" > "/tmp/arcangel-conf-$1.env"
  if [ -n "${4:-}" ]; then echo "ARCANGEL_TP_DEVS=$4" >> "/tmp/arcangel-conf-$1.env"; fi
}

MODEL=""
ask() { # max_tokens
  local mt=$1
  curl -sf --max-time 180 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to $mt slowly.\"}],\"max_tokens\":$mt}" \
    2>&1 | head -c 400
}

# run_phase NAME [ENV=VAL ...]; sets PHASE_RESULT: UP_OK|UP_DEAD|BUSY|STARTFAIL
run_phase() {
  local name=$1; shift
  local fl=/tmp/arcangel-w2-$name.log
  say "PHASE $name: start server ($*) $(date +%T)"
  alive && { echo "PHASE $name: ABORT - stray ArcAngel process still running" | tee -a "$LOG"; return; }
  ( cd "$ARC" && env ARCANGEL_CONFIG="/tmp/arcangel-conf-$name.env" "$@" nohup ./server/run.sh > "$fl" 2>&1 & )
  sleep 3
  local up=0
  for i in $(seq 1 240); do
    if grep -q 'not enough free' "$fl" 2>/dev/null; then PHASE_RESULT=BUSY; return; fi
    if grep -q 'listening' "$fl" 2>/dev/null; then up=1; break; fi
    if grep -q 'Abort was called' "$fl" 2>/dev/null; then return; fi
    alive || return
    sleep 1
  done
  [ "$up" = 1 ] || return
  MODEL=$(curl -s --max-time 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"$/\1/')
  MODEL=${MODEL:-inkling}
  echo "PHASE $name: model $MODEL" | tee -a "$LOG"
  local mt
  for mt in 16 256; do
    t0=$(date +%s)
    out=$(ask "$mt")
    echo "PHASE $name: req mt=$mt took $(( $(date +%s) - t0 ))s: ${out:0:200}" | tee -a "$LOG"
    sleep 10
    if ! alive; then
      echo "PHASE $name: DEAD after mt=$mt" | tee -a "$LOG"
      PHASE_RESULT=UP_DEAD; return
    fi
  done
  curl -s --max-time 5 "http://127.0.0.1:$PORT/stats" 2>/dev/null | head -c 300 | tee -a "$LOG"; echo | tee -a "$LOG"
  echo "PHASE $name: SURVIVED" | tee -a "$LOG"
  PHASE_RESULT=UP_OK
}

kill_server() {
  pkill -f 'inkling_server\.py|server/run\.sh' 2>/dev/null
  for i in $(seq 1 30); do alive || return; sleep 1; done
  pkill -9 -f 'inkling_server\.py|server/run\.sh' 2>/dev/null
  sleep 5
}

PHASE_RESULT=STARTFAIL
wait_cards_free || PHASE_RESULT=BUSY
mkconf A1 copy /home/paul/.local/share/arcangel/dflash2
[ "$PHASE_RESULT" = BUSY ] || run_phase A1
echo "A1 result: $PHASE_RESULT" | tee -a "$LOG"; kill_server; wait_cards_free

if [ "$PHASE_RESULT" = UP_DEAD ] || [ "$PHASE_RESULT" = STARTFAIL ]; then
  say "VRAM before A2: $(vram)"
  PHASE_RESULT=STARTFAIL
  mkconf A2 "" off
  wait_cards_free && run_phase A2
  echo "A2 result: $PHASE_RESULT" | tee -a "$LOG"; kill_server; wait_cards_free
fi

if [ "$PHASE_RESULT" = UP_DEAD ] || [ "$PHASE_RESULT" = STARTFAIL ]; then
  say "VRAM before A3: $(vram)"
  PHASE_RESULT=STARTFAIL
  mkconf A3 "" off 0,0
  wait_cards_free && run_phase A3
  echo "A3 result: $PHASE_RESULT" | tee -a "$LOG"; kill_server; wait_cards_free
fi

say "PHASE B: HOST mode, full real config"
PHASE_RESULT=STARTFAIL
mkconf B copy /home/paul/.local/share/arcangel/dflash2
wait_cards_free && run_phase B ARCANGEL_TP_MODE=host
echo "B result: $PHASE_RESULT" | tee -a "$LOG"; kill_server; wait_cards_free

say "collect"
for f in /tmp/arcangel-w2-A1.log /tmp/arcangel-w2-A2.log /tmp/arcangel-w2-A3.log /tmp/arcangel-w2-B.log; do
  [ -f "$f" ] || continue
  echo "--- $f (last 20 lines) ---" | tee -a "$LOG"
  tail -20 "$f" | tee -a "$LOG"
done
echo "--- dmesg since window start ---" | tee -a "$LOG"
sudo dmesg 2>/dev/null | tail -n +"$((DMARK + 1))" | tee -a "$LOG"
b70 status 2>&1 | tee -a "$LOG" | head -14

say "RESTART LLM (unconditional)"
restart_llm
up=0
for i in $(seq 1 450); do
  if curl -sf --max-time 5 http://127.0.0.1:7570/gw/pi/8082/v1/models >/dev/null 2>&1; then
    up=1; echo "LLM UP after ~$((i * 2))s" | tee -a "$LOG"; break
  fi
  [ $((i % 15)) = 0 ] && echo "waiting for LLM... $((i * 2))s" | tee -a "$LOG"
  sleep 2
done
if [ "$up" = 1 ]; then
  say "WINDOW END OK $(date)"
else
  echo "WARNING: LLM not confirmed after 15 min of polling (it usually comes up; check 'b70 status')" | tee -a "$LOG"
  b70 status 2>&1 | tee -a "$LOG" | head -14
  say "WINDOW END (LLM not confirmed)"
fi
