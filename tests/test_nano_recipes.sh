#!/bin/bash
# Exercise selection through the installer's confirmation step, without installing.
set -euo pipefail
cd "$(dirname "$0")/.."
plan() {
  printf '%s\nn\n' "$2" | ./install.sh --native --no-service --no-opencode --model mistral5 --card "$1" "${@:3}"
}
for card in b570 b580 b50 b60 b70; do
  default=nano-xxs quality=nano-q4 ctx=98304
  case $card in
    b570) quality=nano-hybrid ctx=8192 ;;
    b580) quality=nano-hybrid ;;
    b60|b70) default=nano-q4 ;;
  esac
  result=$(plan "$card" "")
  grep -Fq "Nano $default:" <<<"$result"
  grep -Fq "$ctx context" <<<"$result"
  grep -Fq "nothing changed" <<<"$result"
  result=$(plan "$card" 2)
  grep -Fq "Nano $quality:" <<<"$result"
done
result=$(plan b580 n --setup nano-hybrid --ctx 8192)
grep -Fq "8192 context" <<<"$result"
grep -Fq "179 hot per layer with CPU offload" <<<"$result"
grep -Fq "Seraph" <<<"$result"
if plan b580 n --setup nano-hybrid --model /tmp/model-00001-of-00002.gguf; then exit 1; fi
# MTP is the default where it pays off, with the separate head; --no-mtp and --mtp override it.
for setup in nano-xxs nano-hybrid; do
  result=$(plan b580 n --setup $setup)
  grep -Fq "separate MTP head" <<<"$result"
  result=$(plan b580 n --setup $setup --no-mtp)
  if grep -Fq "MTP head" <<<"$result"; then exit 1; fi
done
result=$(plan b60 n --setup nano-q4)
if grep -Fq "MTP head" <<<"$result"; then exit 1; fi
result=$(plan b60 n --setup nano-q4 --mtp)
grep -Fq "separate MTP head" <<<"$result"
