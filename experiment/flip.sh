#!/bin/bash
# Flip this machine's LLM backend. Three backends, one at a time:
#   arcangel       : ArcAngel TP=2 - both B70s, one engine, port 8082 (fastest single stream)
#   arcangel-slots : ArcAngel 2x TP=1 - one B70 per engine, ports 8081 + 8082 (two parallel sessions)
#   vllm           : b70-launcher's 2x Qwen3.8-27B vLLM containers, ports 8081 + 8082
#   status         : report what is up
#
# Boot behavior follows the last flip (enable/disable is persisted):
#   - last flip = arcangel*  -> ArcAngel comes up on login with the cards
#   - last flip = vllm       -> nothing on the cards until you (re)run 'flip.sh vllm'
#     (the vLLM containers are restart=no, so they never fight for the cards at boot)
#
# Safety:
#   - idempotent: safe to re-run; no-op when already on the target
#   - always ends with exactly one backend up: if ArcAngel does not come up, vLLM is restarted
#   - every phase is time-boxed; the cards must be free before the next backend starts
set -u
export PATH=/home/paul/.local/bin:$PATH
ARC=${ARCANGEL_REPO:-/home/paul/arcangel}
SLOT_PORT=8082
GW=http://127.0.0.1:7570/gw/pi/8082
LOG=/tmp/arcangel-flip.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

slot8081_up() { curl -sf --max-time 5 http://127.0.0.1:8081/health >/dev/null 2>&1; }
slot8082_up() { curl -sf --max-time 5 http://127.0.0.1:8082/health >/dev/null 2>&1; }
inkling_up()  { # is an ArcAngel engine (not vLLM) answering on 8082?
  curl -sf --max-time 5 http://127.0.0.1:8082/v1/models 2>/dev/null | grep -q inkling; }
gw_up()       { curl -sf --max-time 5 "$GW/v1/models" >/dev/null 2>&1; }
tp2_up()      { slot8082_up && inkling_up && ! slot8081_up; }
slots_up()    { slot8081_up && slot8082_up && inkling_up; }

vram_free() { # $1=pci -> free MiB on that card
  sudo cat "/sys/kernel/debug/dri/$1/tile0/vram_mm" 2>/dev/null \
    | awk '/chunk_size:/{ for(i=1;i<=NF;i++) if($i == "free:") { print $(i+1); exit } }' \
    | grep -oE '[0-9]+' | head -1
}
wait_cards_free() {
  local f1 f2 ok=0
  for i in $(seq 1 120); do
    f1=$(vram_free 0000:04:00.0); f2=$(vram_free 0000:09:00.0)
    [ "${f1:-0}" -gt 20000 ] 2>/dev/null && [ "${f2:-0}" -gt 20000 ] 2>/dev/null && { ok=1; break; }
    sleep 2
  done
  [ "$ok" = 1 ] || { say "WARNING: cards not free (04:00.0=${f1:-?}MiB 09:00.0=${f2:-?}MiB)"; return 1; }
  say "cards free (04:00.0=${f1}MiB 09:00.0=${f2}MiB)"
}

stop_all_arcangel() {
  systemctl --user stop arcangel.service arcangel@8081.service arcangel@8082.service 2>/dev/null
  systemctl --user disable arcangel.service arcangel@8081.service arcangel@8082.service 2>/dev/null
}

start_vllm() {
  say "starting vLLM engines (2x Qwen3.8-27B)"
  nohup bash /home/paul/b70-launcher/launch-qwen38-27b.sh > /tmp/b70-restart-flip.log 2>&1 &
  local i
  for i in $(seq 1 450); do
    slot8081_up && slot8082_up && gw_up && { say "vLLM up after ~$((i * 2))s"; return 0; }
    [ $((i % 15)) = 0 ] && say "  waiting for vLLM... $((i * 2))s"
    sleep 2
  done
  say "ERROR: vLLM not up after 15 min (check b70 status)"; return 1
}
stop_vllm() {
  say "stopping vLLM"
  timeout 180 b70 stop --all >>"$LOG" 2>&1
  wait_cards_free
}

start_tp2() {
  say "starting ArcAngel TP=2 (both B70s, port $SLOT_PORT)"
  systemctl --user enable --now arcangel.service
  local i
  for i in $(seq 1 150); do
    tp2_up && { say "ArcAngel TP=2 up after ~$((i * 2))s"; return 0; }
    [ $((i % 10)) = 0 ] && say "  waiting for ArcAngel... $((i * 2))s"
    sleep 2
  done
  say "ERROR: ArcAngel not up after 5 min (journalctl --user -u arcangel.service)"; return 1
}

start_slots() {
  # install unit + per-slot configs from the repo on first use (never overwrites existing)
  local f dst
  for f in "arcangel@.service" "arcangel-8081.env" "arcangel-8082.env"; do
    case "$f" in
      *.service) dst=~/.config/systemd/user/"$f" ;;
      *)         dst=~/.config/arcangel/"$f" ;;
    esac
    if [ ! -f "$dst" ] && [ -f "$ARC/experiment/arcangel-slot/$f" ]; then
      cp "$ARC/experiment/arcangel-slot/$f" "$dst" && say "installed $dst"
    fi
  done
  systemctl --user daemon-reload
  say "starting ArcAngel slots 8081+8082 (one B70 each)"
  systemctl --user disable arcangel.service
  systemctl --user enable --now arcangel@8081.service arcangel@8082.service
  local i
  for i in $(seq 1 150); do
    slots_up && { say "ArcAngel slots up after ~$((i * 2))s"; return 0; }
    [ $((i % 10)) = 0 ] && say "  waiting for ArcAngel slots... $((i * 2))s"
    sleep 2
  done
  say "ERROR: ArcAngel slots not up after 5 min (journalctl --user -u 'arcangel@*')"; return 1
}

# a real completion through the gateway: the true user path (routing, model name, streaming)
gateway_completes() {
  local model
  model=$(curl -sf --max-time 5 "$GW/v1/models" 2>/dev/null | python3 -c 'import sys,json; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)
  [ -n "$model" ] || { say "  gateway model list empty"; return 1; }
  if curl -sf --max-time 120 "$GW/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ok\"}],\"max_tokens\":16}" >/dev/null 2>&1
  then say "  gateway completion OK (model $model)"; return 0
  fi
  say "  WARNING: gateway completion failed"; return 1
}

case "${1:-status}" in
  arcangel)
    if tp2_up; then say "already on ArcAngel TP=2"; exit 0; fi
    stop_vllm || { say "ABORT: cards not free"; exit 1; }
    stop_all_arcangel
    if ! start_tp2; then
      say "ROLLBACK: ArcAngel TP=2 failed to start - restarting vLLM"
      stop_all_arcangel; wait_cards_free || true
      start_vllm || exit 1
      exit 1
    fi
    gateway_completes
    say "FLIP TO ARCANGEL (TP=2) COMPLETE"
    ;;
  arcangel-slots)
    if slots_up; then say "already on ArcAngel slots"; exit 0; fi
    stop_vllm || { say "ABORT: cards not free"; exit 1; }
    stop_all_arcangel
    if ! start_slots; then
      say "ROLLBACK: ArcAngel slots failed to start - restarting vLLM"
      stop_all_arcangel; wait_cards_free || true
      start_vllm || exit 1
      exit 1
    fi
    gateway_completes
    say "FLIP TO ARCANGEL SLOTS COMPLETE"
    ;;
  vllm)
    if slot8081_up && slot8082_up && gw_up && ! inkling_up; then say "already on vLLM"; exit 0; fi
    say "stopping ArcAngel"
    stop_all_arcangel
    wait_cards_free || { say "ABORT: cards not free"; exit 1; }
    start_vllm || exit 1
    gateway_completes
    say "FLIP TO VLLM COMPLETE"
    ;;
  status)
    tp2_up && say "backend: ARCANGEL TP=2 (8082)" || say "arcangel TP=2: down"
    slots_up && say "backend: ARCANGEL SLOTS (8081+8082)" || say "arcangel slots: down"
    gw_up && say "gateway: UP" || say "gateway: DOWN"
    pgrep -f inkling_server >/dev/null 2>&1 && say "inkling_server procs: yes" || true
    ;;
  *)
    echo "usage: flip.sh [arcangel|arcangel-slots|vllm|status]"; exit 2 ;;
esac
