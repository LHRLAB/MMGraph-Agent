#!/bin/bash
# Start KG and MEM search API servers
# Usage:
#   bash scripts/serve.sh --kg_dir /path/to/kg --mem_dir /path/to/mem
#   bash scripts/serve.sh --kg_dir /path/to/kg --mem_dir /path/to/mem --mem_port 8104 --mem_log logs/api_mem_train.log

KG_DIR=""
MEM_DIR=""
MEM_SUBDIR="MEMORY"
KG_PORT=8101
MEM_PORT=8102
KG_LOG="logs/api_kg.log"
MEM_LOG="logs/api_mem.log"
SKIP_KG=0

while [[ $# -gt 0 ]]; do
  case $1 in
    --kg_dir) KG_DIR="$2"; shift 2 ;;
    --mem_dir) MEM_DIR="$2"; shift 2 ;;
    --mem_subdir) MEM_SUBDIR="$2"; shift 2 ;;
    --kg_port) KG_PORT="$2"; shift 2 ;;
    --mem_port) MEM_PORT="$2"; shift 2 ;;
    --kg_log) KG_LOG="$2"; shift 2 ;;
    --mem_log) MEM_LOG="$2"; shift 2 ;;
    --skip_kg) SKIP_KG=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

KG_ARGS=""
MEM_ARGS=""
if [[ -n "$KG_DIR" ]]; then
  KG_ARGS="--expr_dir $KG_DIR"
fi
if [[ -n "$MEM_DIR" ]]; then
  MEM_ARGS="--expr_dir $MEM_DIR"
fi

mkdir -p logs

if [[ $SKIP_KG -eq 0 ]]; then
  echo "Starting KG server on port $KG_PORT..."
  nohup python -m mmgraph_agent.api.kg_server $KG_ARGS > "$KG_LOG" 2>&1 &
  echo "PID: $!"
else
  echo "Skipping KG server (--skip_kg)"
fi

echo "Starting MEM server on port $MEM_PORT..."
nohup python -m mmgraph_agent.api.mem_server $MEM_ARGS --memory_subdir $MEM_SUBDIR --port $MEM_PORT --kg_port $KG_PORT > "$MEM_LOG" 2>&1 &
echo "PID: $!"

echo "Waiting for servers to start..."
sleep 3

# Verify
PORTS_TO_CHECK=($MEM_PORT)
if [[ $SKIP_KG -eq 0 ]]; then
  PORTS_TO_CHECK=($KG_PORT $MEM_PORT)
fi
for port in "${PORTS_TO_CHECK[@]}"; do
  if lsof -i :$port > /dev/null 2>&1; then
    echo "Port $port: OK"
  else
    echo "Port $port: FAILED - check logs/"
  fi
done
