#!/usr/bin/env bash
# 非整除 A:F 拓扑验证脚本(基于 0.32 栈,test/uneven-af-032 分支)
# 用法: bash tools/test_uneven_af.sh [2a2f|3a2f]
#   2a2f = 基线;3a2f = 非整除实验
# 前提: /new_data/cyz/verify030b 环境就绪,afd-plugin 在 test/uneven-af-032
# 说明: mp DP 后端(默认),两个 serve 是独立进程——每侧用独立的
#       ASCEND_RT_VISIBLE_DEVICES 卡片分片,防止 A/F 双双选卡 0 撞物理设备
set -uo pipefail

TOPO=${1:-2a2f}
ROOT=/new_data/cyz/verify030b
MODEL=/new_data/weight/DSV2LiteWeight
PORT=6241          # AFD connector rendezvous
HEALTH_TIMEOUT_MIN=30

case "$TOPO" in
  2a2f) A_DP=2; A_RANKS=2; A_CARDS="0,1";   F_CARDS="2,3" ;;
  3a2f) A_DP=3; A_RANKS=3; A_CARDS="0,1,2"; F_CARDS="3,4" ;;
  3a3f) A_DP=3; A_RANKS=3; A_CARDS="0,1,2"; F_CARDS="3,4,5"; F_DP=3; F_RANKS=3 ;;
  4a2f) A_DP=4; A_RANKS=4; A_CARDS="0,1,2,3"; F_CARDS="4,5" ;;
  *) echo "用法: bash $0 [2a2f|3a2f|3a3f|4a2f]"; exit 1 ;;
esac
F_DP=${F_DP:-2}; F_RANKS=${F_RANKS:-2}

# ---------- 清场(含 Ray worker;pkill -f vllm 杀不到 ray:: 进程) ----------
pkill -f vllm 2>/dev/null; sleep 2
pkill -f "ray::" 2>/dev/null; sleep 1
pkill -9 -f vllm 2>/dev/null; pkill -9 -f "ray::" 2>/dev/null
ray stop --force 2>/dev/null; sleep 2
rm -f /tmp/afd_r_*.json

# ---------- 环境(关键:cd 到不含 vllm 子目录的地方,防命名空间遮蔽) ----------
cd /root
source $ROOT/venv030/bin/activate
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export VLLM_PLUGINS=ascend,afd VLLM_USE_V1=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_GLOBAL_LOG_LEVEL=3
# F 引擎阻塞在 connector 等待循环时,mp execute_model RPC 默认 1836s 超时会把引擎杀掉
# (闲置 ~30 分钟后部署死亡,gloo 报 Connection closed by peer)。拉到 3000s,且就绪后立即测试。
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
# 环境里有 HTTP 代理时,curl 127.0.0.1 会拿到代理的 504(上一轮 health 轮询
# "看不见" 200 的真凶之一)。回环地址必须绕过代理。
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
# mp DP 后端下两个 serve 是独立进程,各自从自己的可见列表从头选卡——
# 不分侧限卡会双双选中卡 0(A 的 DP0 和 F 的 DP0 撞物理设备,
# HCCL 报 "same physical device ID")。每侧独立 ASCEND_RT_VISIBLE_DEVICES。
# 同时覆盖调用 shell 的残留 export,防 Ray/mp 时代的旧值。

AFD_CFG=$(printf '{"afd":{"role":"%s","connector":"CAMP2pAFDConnector","host":"127.0.0.1","port":%d,"num_attention_ranks":%d,"num_ffn_ranks":%d,"compute_gate_on_attention":false}}' ROLE $PORT $A_RANKS $F_RANKS)

COMMON_ARGS="--enforce-eager --max-model-len 4096 --max-num-batched-tokens 16 \
  --max-num-seqs 16 --gpu-memory-utilization 0.2 --no-enable-prefix-caching \
  --distributed-executor-backend uni \
  --enable-expert-parallel"

# ---------- F 侧(端口 8001;卡 = F_CARDS) ----------
FFN_CFG=${AFD_CFG/ROLE/ffn}
ASCEND_RT_VISIBLE_DEVICES=$F_CARDS nohup vllm serve $MODEL --port 8001 $COMMON_ARGS \
  --data-parallel-size $F_DP --data-parallel-size-local $F_DP \
  --worker-cls afd_plugin.v1.worker.npu.AFDNPUFFNWorker \
  --additional-config "$FFN_CFG" > /tmp/afd_f_serve.log 2>&1 &
echo "[$(date +%T)] F 侧已拉起(pid $!),日志 /tmp/afd_f_serve.log"

sleep 5

# ---------- A 侧(端口 8000;卡 = A_CARDS) ----------
ATTN_CFG=${AFD_CFG/ROLE/attention}
ASCEND_RT_VISIBLE_DEVICES=$A_CARDS nohup vllm serve $MODEL --host 127.0.0.1 --port 8000 \
  --served-model-name dsv2lite --seed 1024 \
  --kv-cache-memory-bytes 2147483648 $COMMON_ARGS \
  --data-parallel-size $A_DP --data-parallel-size-local $A_DP \
  --worker-cls afd_plugin.v1.worker.npu.AFDNPUAttentionWorker \
  --additional-config "$ATTN_CFG" > /tmp/afd_a_serve.log 2>&1 &
echo "[$(date +%T)] A 侧已拉起(pid $!),日志 /tmp/afd_a_serve.log"

# ---------- 等就绪 ----------
echo "[$(date +%T)] 等待就绪(拓扑 $TOPO,最长 ${HEALTH_TIMEOUT_MIN} 分钟;每 30s 报活)..."
CODE=000
for i in $(seq 1 $((HEALTH_TIMEOUT_MIN * 12))); do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" -m 15 http://127.0.0.1:8000/health 2>/dev/null)
  [ "$CODE" = "200" ] && break
  if [ $((i % 6)) -eq 0 ]; then
    echo "[$(date +%T)] 仍在等...code=$CODE,A 侧日志尾:"; tail -2 /tmp/afd_a_serve.log | sed 's/^/    /'
  fi
  sleep 5
done
if [ "$CODE" != "200" ]; then
  echo "❌ ${HEALTH_TIMEOUT_MIN} 分钟未就绪。"
  echo "===== A 侧日志尾 40 行:";  tail -40 /tmp/afd_a_serve.log
  echo "===== F 侧日志尾 40 行:";  tail -40 /tmp/afd_f_serve.log
  exit 1
fi
echo "✅ [$(date +%T)] 服务就绪($TOPO:$A_RANKS""A×$F_RANKS""F)"

# ---------- 正确性:固定 prompt 集 ----------
echo; echo "═══════ 正确性($TOPO)═══════"
i=0
for p in "9.11 和 9.9 哪个大?" "北京是哪国的首都?" "一个笼子里有鸡和兔,共35个头94只脚,鸡兔各几只?" "Write a story about a robot"; do
  i=$((i+1)); echo "─── Q$i: $p"
  RESP=$(curl -s -m 60 http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"dsv2lite\",\"prompt\":\"$p\",\"max_tokens\":128,\"temperature\":0}")
  echo "$RESP" | python3 -c "
import json, sys
try:
    r = json.load(sys.stdin)
    print(r['choices'][0]['text'][:300])
except Exception:
    print('!! 解析失败,原始响应:', sys.stdin.read()[:200] if not sys.stdin.isatty() else RESP[:200])" 2>/dev/null \
    || echo "!! 请求失败: ${RESP:0:200}"
  echo
done

# ---------- 速度 ----------
echo "═══════ 速度($TOPO)═══════"
echo "─── 单请求(128 tokens):"
time curl -s -o /dev/null -m 120 http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"dsv2lite","prompt":"Hello","max_tokens":128,"temperature":0}'

echo "─── 12 并发(64 tokens):"
SECONDS=0
for j in $(seq 1 12); do
  curl -s -m 120 http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"dsv2lite","prompt":"Write a story","max_tokens":64,"temperature":0}' \
    > /tmp/afd_r_$j.json &
done
wait
OK=$(grep -l '"text"' /tmp/afd_r_*.json 2>/dev/null | wc -l)
echo "并发成功: ${OK}/12,总耗时: ${SECONDS}s"

echo; echo "═══ 完成($TOPO)。现场保留:F 日志 /tmp/afd_f_serve.log。停止: pkill -f vllm ═══"
