#!/bin/bash
# Verifica se o bot esta ativo e reporta metricas
BOT_DIR=/home/daniel/trading-ml-lab
LOG_DIR="$BOT_DIR/logs"
HEALTH_LOG="$LOG_DIR/health.log"

mkdir -p "$LOG_DIR"

{
    echo "=== MNQ Bot Health Check ==="
    echo "Data/Hora: $(date '+%Y-%m-%d %H:%M:%S')"
    echo ""

    # Status do servico
    STATUS=$(systemctl is-active mnq-bot 2>/dev/null || echo "not-found")
    echo "Servico: $STATUS"

    if [ "$STATUS" = "active" ]; then
        echo "[OK] mnq-bot is running"
    else
        echo "[FAIL] mnq-bot is NOT running (status: $STATUS)"
    fi

    # Ultimo sinal registrado
    LATEST=$(ls -t "$LOG_DIR"/signals_*.csv 2>/dev/null | head -1)
    if [ -n "$LATEST" ]; then
        LINES=$(wc -l < "$LATEST")
        LAST=$(tail -1 "$LATEST")
        echo "Sinais hoje: $((LINES - 1)) | Ultimo: $LAST"
    fi

    # Ticks gravados hoje
    TODAY=$(date +%Y%m%d)
    TICK_FILE="$LOG_DIR/ticks_${TODAY}.jsonl"
    if [ -f "$TICK_FILE" ]; then
        NTICKS=$(wc -l < "$TICK_FILE")
        echo "Ticks replay hoje: $NTICKS"
    fi

    # Memoria e CPU do processo
    PID=$(systemctl show mnq-bot --property=MainPID --value 2>/dev/null)
    if [ -n "$PID" ] && [ "$PID" != "0" ]; then
        ps -p "$PID" -o pid,pcpu,pmem,etime --no-headers 2>/dev/null | \
            awk '{printf "PID: %s | CPU: %s%% | MEM: %s%% | Uptime: %s\n", $1,$2,$3,$4}'
    fi

    echo ""
    echo "Logs: $LOG_DIR"
} | tee "$HEALTH_LOG"
