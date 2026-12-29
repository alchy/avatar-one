#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PORT="${AVATAR_ONE_PORT:-8766}"
PIDF="$ROOT/data/derived/editor/web.pid"
LOGF="$ROOT/data/derived/editor/web.log"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="python3"

cmd="${1:-status}"
open_flag="${2:-}"

stop_srv() {
  if [ -f "$PIDF" ]; then
    pid="$(cat "$PIDF" || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      sleep 0.4
      echo "zastaveno (PID $pid)"
    fi
    rm -f "$PIDF"
  fi
}

start_srv() {
  mkdir -p "$(dirname "$PIDF")"
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "už běží (PID $(cat "$PIDF")): http://127.0.0.1:$PORT/"
  else
    PYTHONPATH="$ROOT/python/src" \
    ITHACA_THREADS="${ITHACA_THREADS:-4}" \
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" \
      nohup "$PY" -m avatar_one.web --port "$PORT" >"$LOGF" 2>&1 &
    pid=$!
    echo "$pid" >"$PIDF"
    sleep 0.6
    if kill -0 "$pid" 2>/dev/null; then
      echo "běží (PID $pid): http://127.0.0.1:$PORT/  (log $LOGF)"
    else
      rm -f "$PIDF"
      echo "chyba při startu serveru (PID $pid skončil) — výpis logu $LOGF:" >&2
      tail -n 20 "$LOGF" >&2 || true
      exit 1
    fi
  fi
  if [ "$open_flag" = "--open" ]; then
    open "http://127.0.0.1:$PORT/" 2>/dev/null || true
  fi
}

case "$cmd" in
  start) start_srv ;;
  stop) stop_srv ;;
  restart) stop_srv; start_srv ;;
  status)
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
      echo "běží (PID $(cat "$PIDF")): http://127.0.0.1:$PORT/"
      curl -s -o /dev/null -w "  /           %{http_code}\n" "http://127.0.0.1:$PORT/"
      curl -s -o /dev/null -w "  /api/status %{http_code}\n" "http://127.0.0.1:$PORT/api/status"
    else
      echo "neběží"
      exit 1
    fi
    ;;
  *) echo "Použití: $0 start|stop|restart|status [--open]"; exit 2 ;;
esac
