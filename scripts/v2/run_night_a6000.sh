#!/bin/bash
# A6000 夜间批量：可靠性 peer 原型 / FedFA / MPC / 组合 变体
set -uo pipefail
cd /home/fwl/Project/fedcosp
export PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
OUT=outputs/v2/setting1_m_clean
mkdir -p "$OUT"

run() {
  local name="$1"; local gpu="$2"; local setting="$3"; shift 3
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu}, ${setting})"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting "$setting" --rounds 100 --seed "${SEED:-3407}" \
        --device "$gpu" --out "$OUT/${name}" \
        --mode shared_only --cl-peer-weight 0.2 "$@" \
        > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

# ---- wave 1: reliability + EMA ----
SEED=3407 run night_rel_main_s3407 cuda:0 Setting1_M_clean --peer-weight-mode reliability --peer-ema 0.5 &
SEED=2025 run night_rel_main_s2025 cuda:1 Setting1_M_clean --peer-weight-mode reliability --peer-ema 0.5 &
SEED=3407 run night_rel_dev_s3407 cuda:2 Setting1_M_dev_clean --peer-weight-mode reliability --peer-ema 0.5 &
SEED=2025 run night_rel_dev_s2025 cuda:3 Setting1_M_dev_clean --peer-weight-mode reliability --peer-ema 0.5 &
wait

# ---- wave 2: reliability + domain-aware + fedprox ----
SEED=3407 run night_reldomfp_main_s3407 cuda:0 Setting1_M_clean --peer-weight-mode reliability --peer-ema 0.5 --peer-domain-aware --fedprox-mu 0.01 &
SEED=2025 run night_reldomfp_main_s2025 cuda:1 Setting1_M_clean --peer-weight-mode reliability --peer-ema 0.5 --peer-domain-aware --fedprox-mu 0.01 &
SEED=3407 run night_reldomfp_dev_s3407 cuda:2 Setting1_M_dev_clean --peer-weight-mode reliability --peer-ema 0.5 --peer-domain-aware --fedprox-mu 0.01 &
SEED=2025 run night_reldomfp_dev_s2025 cuda:3 Setting1_M_dev_clean --peer-weight-mode reliability --peer-ema 0.5 --peer-domain-aware --fedprox-mu 0.01 &
wait

# ---- wave 3: FedFA + fedprox ----
SEED=3407 run night_fedfa_main_s3407 cuda:0 Setting1_M_clean --fedfa --fedprox-mu 0.01 &
SEED=2025 run night_fedfa_main_s2025 cuda:1 Setting1_M_clean --fedfa --fedprox-mu 0.01 &
SEED=3407 run night_fedfa_dev_s3407 cuda:2 Setting1_M_dev_clean --fedfa --fedprox-mu 0.01 &
SEED=2025 run night_fedfa_dev_s2025 cuda:3 Setting1_M_dev_clean --fedfa --fedprox-mu 0.01 &
wait

# ---- wave 4: MPC + fedprox ----
SEED=3407 run night_mpc_main_s3407 cuda:0 Setting1_M_clean --mpc-weight 0.1 --fedprox-mu 0.01 &
SEED=2025 run night_mpc_main_s2025 cuda:1 Setting1_M_clean --mpc-weight 0.1 --fedprox-mu 0.01 &
SEED=3407 run night_mpc_dev_s3407 cuda:2 Setting1_M_dev_clean --mpc-weight 0.1 --fedprox-mu 0.01 &
SEED=2025 run night_mpc_dev_s2025 cuda:3 Setting1_M_dev_clean --mpc-weight 0.1 --fedprox-mu 0.01 &
wait

# ---- wave 5: combined ----
SEED=3407 run night_comb_main_s3407 cuda:0 Setting1_M_clean --peer-weight-mode reliability --peer-ema 0.5 --peer-domain-aware --fedfa --mpc-weight 0.1 --fedprox-mu 0.01 &
SEED=2025 run night_comb_main_s2025 cuda:1 Setting1_M_clean --peer-weight-mode reliability --peer-ema 0.5 --peer-domain-aware --fedfa --mpc-weight 0.1 --fedprox-mu 0.01 &
SEED=3407 run night_comb_dev_s3407 cuda:2 Setting1_M_dev_clean --peer-weight-mode reliability --peer-ema 0.5 --peer-domain-aware --fedfa --mpc-weight 0.1 --fedprox-mu 0.01 &
SEED=2025 run night_comb_dev_s2025 cuda:3 Setting1_M_dev_clean --peer-weight-mode reliability --peer-ema 0.5 --peer-domain-aware --fedfa --mpc-weight 0.1 --fedprox-mu 0.01 &
wait

# ---- wave 6: seed/motif grid ----
SEED=7777 run night_clonly_main_s7777 cuda:0 Setting1_M_clean &
SEED=7777 run night_motif_main_s7777 cuda:1 Setting1_M_clean --motif --motif-slots 16 &
SEED=2025 run night_clonly_w03_main_s2025 cuda:2 Setting1_M_clean --mpc-weight 0 --cl-peer-weight 0.3 &
SEED=7777 run night_clonly_dev_s7777 cuda:3 Setting1_M_dev_clean --cl-peer-weight 0.2 &
wait
echo NIGHT_A6000_DONE
