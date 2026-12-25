#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$DIR/.env" ]]; then
  set -a; source "$DIR/.env"; set +a
fi
PORT="${GLM53_FLASH_PORT:-8126}"
HOST="${GLM53_FLASH_HOST:-0.0.0.0}"
PIDFILE="/tmp/glm53-flash-metal-${PORT}.pid"
LOGFILE="/tmp/glm53-flash-metal-${PORT}.log"

MODEL_DEFAULT="$HOME/models/TensorFold/GLM-5.3-Flash-MLX-oQ4-MTP"
MODEL="${GLM53_MODEL:-${MODEL_DIR:-$MODEL_DEFAULT}}"

cmd="${1:-start}"
shift || true

stop_server() {
  if [[ -f "$PIDFILE" ]]; then
    pid="$(cat "$PIDFILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 1 30); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.2
      done
      pkill -KILL -P "$pid" 2>/dev/null || true
      kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$PIDFILE"
  fi
  pids="$(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)"
  if [[ -n "$pids" ]]; then
    kill -TERM $pids 2>/dev/null || true
    sleep 1
    kill -KILL $pids 2>/dev/null || true
  fi
}

case "$cmd" in
  stop)
    stop_server
    ;;
  status)
    lsof -nP -iTCP:"$PORT" -sTCP:LISTEN
    ;;
  start|restart)
    stop_server
    if [[ ! -f "$DIR/build/glm53-flash-http" || ! -f "$DIR/build/libglm53_flash_metal.dylib" ]]; then
      (cd "$DIR" && make -j4)
    fi
    if [[ ! -d "$DIR/.venv" ]]; then
      uv sync --project "$DIR"
    fi
    SLOTS="${GLM53_SLOTS:-64}"
    MAX_CTX="${GLM53_MAX_CTX:-524288}"
    if [[ "${GLM53_USE_PYTHON_SERVER:-0}" == "1" ]]; then
      nohup /usr/sbin/taskpolicy -a -t 0 -l 0 caffeinate -dims "$DIR/.venv/bin/python" "$DIR/server.py" \
        --model "$MODEL" --host "$HOST" --port "$PORT" \
        --max-ctx "$MAX_CTX" --slots "$SLOTS" --mtp-depth 4 --batch-k 2 "$@" \
        >"$LOGFILE" 2>&1 &
    else
      nohup /usr/sbin/taskpolicy -a -t 0 -l 0 caffeinate -dims "$DIR/build/glm53-flash-http" \
        --model "$MODEL" --host "$HOST" --port "$PORT" \
        --max-ctx "$MAX_CTX" --slots "$SLOTS" --mtp-depth 4 --batch-k 2 \
        --repo-dir "$DIR" "$@" \
        >"$LOGFILE" 2>&1 &
    fi
    echo $! > "$PIDFILE"
    for _ in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        exit 0
      fi
      sleep 0.25
    done
    echo "glm53-flash-metal failed to start on :${PORT}; check $LOGFILE" >&2
    exit 1
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status}" >&2
    exit 2
    ;;
esac
