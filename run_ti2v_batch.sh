#!/usr/bin/env bash
set -euo pipefail

EDGE_REPO=/home/admin/github/Wan2.2
EDGE_MODELS=/home/admin/models
EDGE_BENCH=/home/admin/wan22-bench
SPARK_REPO=/home/dgx/github/Wan2.2
SPARK_MODELS=/home/dgx/models
SPARK_BENCH=/home/dgx/wan22-bench
IMAGE=wan22-gb10:cu130
IFACE=enp1s0f0np0
MASTER=10.31.36.2
SPARK=spark-direct36

run_case() {
  local name="$1"; shift
  local port="$1"; shift
  local edge_log="$EDGE_BENCH/logs/${name}.edge.log"
  local spark_log="$EDGE_BENCH/logs/${name}.spark.log"
  local edge_mem="$EDGE_BENCH/logs/${name}.edge.mem.tsv"
  local spark_mem="$EDGE_BENCH/logs/${name}.spark.mem.tsv"
  local out_edge="$EDGE_BENCH/outputs/${name}.mp4"
  local out_spark="$SPARK_BENCH/outputs/${name}.mp4"
  local remote_args
  printf -v remote_args '%q ' "$@" --save_file "/bench/outputs/${name}.mp4"

  echo "== $name =="
  rm -f "$edge_log" "$spark_log" "$edge_mem" "$spark_mem" "$out_edge"
  ssh "$SPARK" "rm -f '$SPARK_BENCH/logs/${name}.spark.log' '$SPARK_BENCH/logs/${name}.spark.mem.tsv' '$out_spark'"

  ssh "$SPARK" "nohup sh -c 'while true; do printf \"%s\\t\" \"\$(date -Is)\"; awk \"/MemAvailable/ {print \\\$2}\" /proc/meminfo; sleep 2; done' > '$SPARK_BENCH/logs/${name}.spark.mem.tsv' 2>/dev/null & echo \$!" > "$EDGE_BENCH/logs/${name}.spark_mem.pid"
  local spark_mem_pid
  spark_mem_pid="$(cat "$EDGE_BENCH/logs/${name}.spark_mem.pid")"

  ssh "$SPARK" "nohup sudo -n docker run --rm --gpus all --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864 --device=/dev/infiniband -e NCCL_DEBUG=WARN -e NCCL_SOCKET_IFNAME=$IFACE -e GLOO_SOCKET_IFNAME=$IFACE -v $SPARK_REPO:/workspace/Wan2.2:ro -v $SPARK_MODELS:/models:ro -v $SPARK_BENCH:/bench --entrypoint /usr/local/bin/torchrun $IMAGE --nnodes=2 --nproc_per_node=1 --node_rank=1 --master_addr=$MASTER --master_port=$port /workspace/Wan2.2/generate.py $remote_args > $SPARK_BENCH/logs/${name}.spark.log 2>&1 & echo \$!" > "$EDGE_BENCH/logs/${name}.spark.pid"

  (while true; do awk '/MemAvailable/ {print strftime("%Y-%m-%dT%H:%M:%S%z"), $2}' /proc/meminfo; sleep 2; done > "$edge_mem") &
  local edge_mem_pid=$!

  set +e
  sudo -n docker run --rm --gpus all --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864 --device=/dev/infiniband \
    -e NCCL_DEBUG=WARN -e NCCL_SOCKET_IFNAME="$IFACE" -e GLOO_SOCKET_IFNAME="$IFACE" \
    -v "$EDGE_REPO:/workspace/Wan2.2:ro" -v "$EDGE_MODELS:/models:ro" -v "$EDGE_BENCH:/bench" \
    --entrypoint /usr/local/bin/torchrun "$IMAGE" \
    --nnodes=2 --nproc_per_node=1 --node_rank=0 --master_addr="$MASTER" --master_port="$port" \
    /workspace/Wan2.2/generate.py "$@" --save_file "/bench/outputs/${name}.mp4" > "$edge_log" 2>&1
  local rc=$?
  set -e

  kill "$edge_mem_pid" 2>/dev/null || true
  ssh "$SPARK" "kill '$spark_mem_pid' 2>/dev/null || true; cp '$SPARK_BENCH/logs/${name}.spark.log' '$SPARK_BENCH/logs/${name}.spark.mem.tsv' '$SPARK_BENCH/outputs/${name}.mp4' /tmp/ 2>/dev/null || true" >/dev/null 2>&1 || true
  rsync -a "$SPARK:$SPARK_BENCH/logs/${name}.spark.log" "$spark_log" >/dev/null 2>&1 || true
  rsync -a "$SPARK:$SPARK_BENCH/logs/${name}.spark.mem.tsv" "$spark_mem" >/dev/null 2>&1 || true

  if [[ $rc -ne 0 ]]; then
    echo "FAILED $name rc=$rc"
    tail -n 80 "$edge_log" || true
    tail -n 80 "$spark_log" || true
    return "$rc"
  fi
  ls -lh "$out_edge"
}

COMMON=(--task ti2v-5B --ckpt_dir /models/Wan2.2-TI2V-5B --dit_fsdp --t5_fsdp --ulysses_size 2 --offload_model False --frame_num 49 --sample_steps 50)

run_case ti2v_coffee_49f_50s_seed430001 29631 "${COMMON[@]}" --size '1280*704' --base_seed 430001 --prompt 'Sharp realistic close-up of a white ceramic coffee cup on a wooden table, warm morning sunlight from a side window, clearly visible thin steam curling upward, subtle slow camera push-in, crisp cup rim, stable composition, no text, no watermark'
run_case ti2v_watch_49f_50s_seed430001 29632 "${COMMON[@]}" --size '1280*704' --base_seed 430001 --prompt 'Macro realistic shot of a stainless steel mechanical wristwatch lying on dark walnut wood, soft window light, tiny second hand ticking smoothly, subtle camera arc from left to right, crisp engraved dial details, controlled reflections, stable composition, no text, no watermark'
run_case ti2v_character_t2v_49f_50s_seed430001 29633 "${COMMON[@]}" --size '704*1280' --base_seed 430001 --prompt 'Full body stylized cartoon boy standing naturally, round glasses, short black hair, dark gray t-shirt, black athletic pants, white running shoes, black backpack, clean white studio background, the camera slowly orbits around the character from front toward side view, consistent face and clothing, no text, no watermark'
run_case ti2v_character_sheet_i2v_49f_50s_seed430001 29634 "${COMMON[@]}" --size '704*1280' --base_seed 430001 --image /bench/inputs/character_sheet.png --prompt 'Use the character design sheet as reference. Animate the boy as a full body 3D turntable: the camera slowly orbits around him from front view toward side view, preserving round glasses, short black hair, dark gray shirt, black pants, white running shoes and black backpack. Clean white studio background, stable proportions, no extra text, no watermark'
run_case ti2v_character_front_i2v_49f_50s_seed430001 29635 "${COMMON[@]}" --size '704*1280' --base_seed 430001 --image /bench/inputs/character_front.png --prompt 'Use the front-view character as reference. Animate a full body 3D turntable: the camera slowly orbits around the boy from front view toward side view, preserving round glasses, short black hair, dark gray shirt, black pants, white running shoes and black backpack. Clean white studio background, stable proportions, no text, no watermark'
