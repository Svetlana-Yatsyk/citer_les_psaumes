#!/bin/bash
# -*- coding: utf-8 -*-

#SBATCH --job-name=passim_chunks
#SBATCH --output=/pbs/home/s/syatsyk/syatsyk/citer_les_psaumes/logs/chunks_250/passim_%A_%a.out
#SBATCH --error=/pbs/home/s/syatsyk/syatsyk/citer_les_psaumes/logs/chunks_250/passim_%A_%a.err
#SBATCH --time=16:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --array=1-504

set -euo pipefail

# ===== Настройка окружения =====
source /pbs/home/s/syatsyk/venvs/passim_env_311/bin/activate

export PYSPARK_PYTHON=/pbs/home/s/syatsyk/venvs/passim_env_311/bin/python
export PYSPARK_DRIVER_PYTHON=/pbs/home/s/syatsyk/venvs/passim_env_311/bin/python

export SPARK_HOME=/sps/humanum/user/syatsyk/text_reuse/passim/spark-3.5.5-bin-hadoop3
export PATH=$SPARK_HOME/bin:$PATH

# === Spark temp directories ===
export SPARK_LOCAL_DIRS=/sps/humanum/user/syatsyk/tmp_spark
export TMPDIR=/sps/humanum/user/syatsyk/tmp_spark
export TEMP=/sps/humanum/user/syatsyk/tmp_spark
export TMP=/sps/humanum/user/syatsyk/tmp_spark

mkdir -p /sps/humanum/user/syatsyk/tmp_spark
chmod 700 /sps/humanum/user/syatsyk/tmp_spark

export SPARK_SUBMIT_ARGS="--master local[1] \
  --driver-memory 16G \
  --executor-memory 16G \
  --conf spark.local.dir=/sps/humanum/user/syatsyk/tmp_spark \
  --conf spark.executor.memoryOverhead=1024 \
  --conf spark.python.worker.reuse=false"

# ===== Параметры Passim =====
n=7
a=50
m=5
l=2
u=100
g=600
param_id="n${n}_a${a}_m${m}_df${l}-${u}_g${g}"

# ===== Путь к директории со всеми чанками (где лежит chunk_list.txt) =====
split_root="/pbs/home/s/syatsyk/syatsyk/citer_les_psaumes/data/data_jsonl/splitted_250"

chunk_list="${split_root}/chunk_250_list.txt"

# ===== Выбираем чанк по номеру задачи =====
json_rel="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$chunk_list" | tr -d '\r' || true)"

if [[ -z "${json_rel}" ]]; then
  echo "[$(date)] ❗ ERROR: empty line for task id ${SLURM_ARRAY_TASK_ID} in $chunk_list"
  exit 1
fi

json_file="${split_root}/${json_rel#./}"

echo "[$(date)] Resolved file path: $json_file"

if [[ ! -f "$json_file" ]]; then
  echo "[$(date)] ❗ ERROR: File not found: $json_file"
  exit 1
fi

# ===== Выходная папка рядом с инпутом =====
folder="$(dirname "$json_file")"
outdir="${folder}/passim_out_${param_id}"

# (опционально) пропускать уже готовые
if [[ -f "$outdir/out.json" ]]; then
  echo "[$(date)] ⏭️  out.json exists, skipping: $outdir"
  exit 0
fi

echo "[$(date)] Running Passim on: $json_file"
echo "[$(date)] Output → $outdir"

mkdir -p "$outdir"

timeout 8h passim "$json_file" "$outdir" \
  -n "$n" -a "$a" -m "$m" -l "$l" -u "$u" -g "$g" \
  > "$outdir/log.out" 2> "$outdir/log.err" || {
    echo "[$(date)] ❗ ERROR or TIMEOUT" >> "$outdir/log.err"
    exit 1
  }

echo "[$(date)] ✔ Finished successfully"
