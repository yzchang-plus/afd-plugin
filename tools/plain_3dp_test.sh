#!/usr/bin/env bash
# 纯 vLLM 3 DP 对照实验(无 AFD)——验证"奇数 A rank"是否为底层问题
# 用法: 在 NODE1 上 bash tools/plain_3dp_test.sh
set -uo pipefail

MODEL=/new_data/weight/DSV2LiteWeight

# ---------- 清场 ----------
pkill -f vllm 2>/dev/null; sleep 3; pkill -9 -f vllm 2>/dev/null
rm -f /tmp/p3_*.json

# ---------- 环境 ----------
cd /root
source /new_data/cyz/verify030b/venv030/bin/activate
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1,2
# 关键隔离:venv 里的 afd-plugin 是 editable 安装,vLLM 默认会自动发现并加载它。
# 显式只留 ascend,保证这真的是"纯 vLLM"对照,不被 AFD 补丁污染。
export VLLM_PLUGINS=ascend
export VLLM_USE_V1=1
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

# ---------- 启动(纯 vLLM 3 DP,无 AFD) ----------
nohup vllm serve $MODEL \
  --host 127.0.0.1 --port 8000 \
  --served-model-name dsv2lite --seed 1024 \
  --max-model-len 4096 --enforce-eager \
  --max-num-batched-tokens 16 --max-num-seqs 16 \
  --gpu-memory-utilization 0.2 \
  --data-parallel-size 3 \
  --distributed-executor-backend uni \
  --enable-expert-parallel \
  > /tmp/plain_3dp.log 2>&1 &

echo "[$(date +%T)] 纯 vLLM 3DP 已拉起(pid $!),日志 /tmp/plain_3dp.log"

# ---------- 等就绪(5 分钟) ----------
echo "[$(date +%T)] 等待就绪(最长 5 分钟,每 15s 报活)..."
CODE=000
for i in $(seq 1 20); do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" -m 5 --noproxy '*' http://127.0.0.1:8000/health)
  [ "$CODE" = "200" ] && break
  [ $((i % 3)) -eq 0 ] && echo "[$(date +%T)] 仍在等...code=$CODE,日志尾:" && tail -1 /tmp/plain_3dp.log | sed 's/^/    /'
  sleep 15
done

if [ "$CODE" != "200" ]; then
  echo "❌ 5 分钟未就绪(引擎可能仍在加载,先看日志尾再下结论)。日志尾 40 行:"
  tail -40 /tmp/plain_3dp.log
  echo "错误行:"
  grep -n "ERROR\|Vector core\|timeout\|Segfault\|died" /tmp/plain_3dp.log | tail -10
  exit 1
fi
echo "✅ [$(date +%T)] 纯 vLLM 3DP 服务就绪"

# ---------- 正确性 ----------
echo; echo "═══════ 正确性(纯 vLLM 3DP)═══════"
for p in "北京是哪国的首都?" "1+1等于几?" "Hello" "Write a short joke"; do
  echo "─── $p"
  RESP=$(curl -s --noproxy '*' -m 60 http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"dsv2lite\",\"prompt\":\"$p\",\"max_tokens\":64,\"temperature\":0}")
  echo "$RESP" | python3 -c "
import json, sys
try:
    r = json.load(sys.stdin)
    print(r['choices'][0]['text'][:200])
except Exception:
    print('!! 请求失败')" 2>/dev/null || echo "!! 请求失败"
  echo
done

# ---------- 12 并发 ----------
echo "═══════ 12 并发(纯 vLLM 3DP)═══════"
SECONDS=0
for j in $(seq 1 12); do
  curl -s --noproxy '*' -m 60 http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"dsv2lite","prompt":"Hello","max_tokens":32,"temperature":0}' \
    > /tmp/p3_$j.json &
done
wait
OK=$(grep -l '"text"' /tmp/p3_*.json 2>/dev/null | wc -l)
echo "并发成功: ${OK}/12,总耗时: ${SECONDS}s"

# ---------- 日志检查 ----------
echo; echo "═══════ 日志检查 ══════"
ERRORS=$(grep -c "ERROR\|Vector core\|timeout\|Segfault" /tmp/plain_3dp.log 2>/dev/null || echo 0)
echo "日志中的错误/超时/Segfault 行数: $ERRORS"
if [ "$ERRORS" != "0" ]; then
  echo "--- 错误行:"
  grep -n "ERROR\|Vector core\|timeout\|Segfault" /tmp/plain_3dp.log | tail -5
fi

echo; echo "═══ 完成。停止: pkill -f vllm ═══"
