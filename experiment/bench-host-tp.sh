#!/bin/bash
# Benchmark window for ArcAngel on the two Arc Pro B70s (host-mode TP).
# One controlled pass: stop the b70 LLM, run three server phases with a request
# ladder, parse the per-request numbers the server logs, restart the LLM.
#
#   B1: single card (TP=0),        ctx 65536  - baseline
#   B2: TP=2 host mode,            ctx 65536  - fair 2-card comparison
#   B3: TP=2 host mode (production ctx 1048576) - decode + prefill ladder
#
# Every phase runs spec + DFlash2 (the production config); only TP and ctx vary.
# The server logs one line per request:
#   request: prompt N (N new, X s), generated M at S tok/s, A of D drafted tokens kept in K checks, finish ...
# We collect those lines verbatim (plus /stats) as the benchmark data.
#
# Log: /tmp/arcangel-bench.log (+ /tmp/arcangel-bench-<phase>.log per phase)
set -u
export PATH=/home/paul/.local/bin:$PATH
LOG=/tmp/arcangel-bench.log
PORT=8081
ARC=/home/paul/arcangel
BASE=~/.config/arcangel/arcangel.env
LLM_UP() { curl -sf --max-time 5 http://127.0.0.1:7570/gw/pi/8082/v1/models >/dev/null 2>&1; }
LLM_RESTARTED=0
restart_llm() {
  [ "$LLM_RESTARTED" = 1 ] && return
  LLM_RESTARTED=1
  nohup bash /home/paul/b70-launcher/launch-qwen38-27b.sh > /tmp/b70-restart-bench.log 2>&1 &
}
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

vram_free() { # $1=pci -> free MiB on that card
  sudo cat "/sys/kernel/debug/dri/$1/tile0/vram_mm" 2>/dev/null \
    | awk '/chunk_size:/{ for(i=1;i<=NF;i++) if($i == "free:") { print $(i+1); exit } }' \
    | grep -oE '[0-9]+' | head -1
}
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
alive() { pgrep -f 'inkling_server\.py|server/run\.sh' >/dev/null 2>&1; }
kill_server() {
  pkill -f 'inkling_server\.py|server/run\.sh' 2>/dev/null
  for i in $(seq 1 30); do alive || return; sleep 1; done
  pkill -9 -f 'inkling_server\.py|server/run\.sh' 2>/dev/null
  sleep 5
}

say "BENCH WINDOW START $(date)"
DMARK=$(sudo dmesg 2>/dev/null | wc -l)
echo "dmesg lines at start: $DMARK" | tee -a "$LOG"

say "b70 stop --all"
timeout 180 b70 stop --all 2>&1 | tee -a "$LOG"
echo "stop rc=${PIPESTATUS[0]}" | tee -a "$LOG"
systemctl --user stop arcangel 2>/dev/null || true
sleep 10

# conf for a phase: $1=name $2=TP (0 or 2) $3=CTX $4=TP_MODE (optional)
mkconf() {
  sed -e "s|^ARCANGEL_PORT=.*|ARCANGEL_PORT=$PORT|" \
      -e "s|^ARCANGEL_TP=.*|ARCANGEL_TP=$2|" \
      -e "s|^ARCANGEL_CTX=.*|ARCANGEL_CTX=$3|" \
      "$BASE" > "/tmp/arcangel-bench-$1.env"
  [ -n "${4:-}" ] && echo "ARCANGEL_TP_MODE=$4" >> "/tmp/arcangel-bench-$1.env"
}

MODEL=""
# distinctive marker so bench requests are findable in the server log even when
# live traffic (the 8081 port's usual residents) interleaves
ask() { # $1=max_tokens $2=prompt text
  local mt=$1 pt=${2:-BENCHMARKER count from 1 to $mt slowly.}
  curl -sf --max-time 300 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"$pt\"}],\"max_tokens\":$mt}" \
    -o /dev/null -w 'http=%{http_code} t=%{time_total}s'
}
long_prompt() { # $1=approx token target (~11 tokens per sentence)
  local n=$(( $1 / 11 ))
  { echo -n "BENCHMARKER long-context probe. "; awk -v n="$n" 'BEGIN{for(i=0;i<n;i++) printf "The quick brown fox jumps over the lazy dog. "}'; }
}

# start_server NAME [ENV=VAL ...] -> 0 if it reached 'listening'
start_server() {
  local name=$1; shift
  local fl=/tmp/arcangel-bench-$name.log
  say "PHASE $name: start ($*) $(date +%T)"
  alive && { echo "PHASE $name: ABORT - stray ArcAngel process still running" | tee -a "$LOG"; return 1; }
  ( cd "$ARC" && env ARCANGEL_CONFIG="/tmp/arcangel-bench-$name.env" "$@" nohup ./server/run.sh > "$fl" 2>&1 & )
  sleep 3
  for i in $(seq 1 240); do
    if grep -q 'not enough free' "$fl" 2>/dev/null; then echo "PHASE $name: BUSY" | tee -a "$LOG"; return 1; fi
    if grep -q 'listening' "$fl" 2>/dev/null; then return 0; fi
    if grep -q 'Abort was called' "$fl" 2>/dev/null; then echo "PHASE $name: ABORT at start" | tee -a "$LOG"; return 1; fi
    alive || { echo "PHASE $name: server died at start (see log)" | tee -a "$LOG"; return 1; }
    sleep 1
  done
  echo "PHASE $name: startup timeout" | tee -a "$LOG"; return 1
}

bench() { # $1=name [extra: prefill]
  local name=$1; shift
  local fl=/tmp/arcangel-bench-$name.log
  MODEL=$(curl -s --max-time 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"$/\1/')
  MODEL=${MODEL:-inkling}
  echo "PHASE $name: model $MODEL" | tee -a "$LOG"
  local mt
  echo "PHASE $name: warmup" | tee -a "$LOG"
  ask 64 >/dev/null; sleep 3
  for mt in 256 512 1024; do
    echo "PHASE $name: req mt=$mt -> $(ask "$mt")" | tee -a "$LOG"
    sleep 3
    alive || { echo "PHASE $name: DEAD after mt=$mt" | tee -a "$LOG"; return 1; }
  done
  if [ "${1:-}" = prefill ]; then
    local lp
    for lp in 4096 8192; do
      local p
      p=$(long_prompt "$lp")
      echo "PHASE $name: prefill prompt~${lp}tok len=${#p} -> $(ask 16 "$p")" | tee -a "$LOG"
      sleep 3
      alive || { echo "PHASE $name: DEAD after prefill~$lp" | tee -a "$LOG"; return 1; }
    done
  fi
  echo "--- PHASE $name: request log lines ---" | tee -a "$LOG"
  grep '^request:' "$fl" | tee -a "$LOG"
  curl -s --max-time 5 "http://127.0.0.1:$PORT/stats" 2>/dev/null | head -c 400 | tee -a "$LOG"; echo | tee -a "$LOG"
}

run_phase() { # $1=name $2=TP $3=CTX $4=TP_MODE(optional) $5=prefill(optional)
  local name=$1 tp=$2 ctx=$3 tpmode=${4:-} pre=${5:-}
  wait_cards_free || return
  mkconf "$name" "$tp" "$ctx" "$tpmode"
  start_server "$name" || { kill_server; return; }
  bench "$name" "$pre"
  kill_server
  wait_cards_free
}

# run detached so a foreground/tool timeout can never kill the window:
#   nohup setsid bash experiment/bench-host-tp.sh </dev/null >/dev/null 2>&1 &
# then poll: tail -n 30 /tmp/arcangel-bench.log
run_phase B1 0 65536
run_phase B2 2 65536 host
run_phase B3 2 1048576 host prefill

say "collect"
echo "--- dmesg since window start (GPU faults?) ---" | tee -a "$LOG"
sudo dmesg 2>/dev/null | tail -n +"$((DMARK + 1))" | head -40 | tee -a "$LOG"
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
  say "BENCH WINDOW END OK $(date)"
else
  echo "WARNING: LLM not confirmed after 15 min (check 'b70 status')" | tee -a "$LOG"
  say "BENCH WINDOW END (LLM not confirmed)"
fi
