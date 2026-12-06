#!/usr/bin/env bash
# Local watchdog for teacher training: resume from the newest checkpoint, restart on hang/crash, stop on success.
#
#   bash scripts/tools/supervise_teacher.sh
#   ATTACH_PID=<pid> ATTACH_LOG=<log> bash scripts/tools/supervise_teacher.sh   # adopt a run that is already going
#   TOTAL=8000 NUM_ENVS=2048 MINI_BATCHES=12 RUN_GLOB='*local2048*' bash scripts/tools/supervise_teacher.sh
#   DEVICE=cuda:3 PYTHON_ENV=none ... bash scripts/tools/supervise_teacher.sh   # GPU 3, already activated env
#
# Prints exactly one final line:
#   SUCCESS ...    mean consecutive_success over the last CS_WINDOW logged iterations >= CS_TARGET (process left running;
#                  a per-iteration CS is too noisy: at a mean of ~0.6 single iterations already exceed 1 about 7% of the time)
#   EXITED ...     reached TOTAL iterations
#   GPU BROKEN ... CUDA cannot initialize (driver needs a reboot); nothing is restarted
#   ENV BROKEN ... no usable python / conda env (torch, isaacsim, isaaclab, rsl_rl or goaldex not installed)
#   GAVE UP ...    more than MAX_RESTARTS restarts
# A hang is detected by the training log being silent for STALL_S seconds (a deadlocked Isaac Sim process stays
# alive with an idle GPU, so checking the PID alone is not enough). Events are appended to logs/teacher_supervisor.log.
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
# Python environment: PYTHON_ENV=<conda env name> (default env_isaaclab) if conda is found; otherwise (or with
# PYTHON_ENV=none) the `python` already on PATH is used, e.g. an activated venv.
PYTHON_ENV=${PYTHON_ENV:-env_isaaclab}
if [ "$PYTHON_ENV" != "none" ]; then
  for c in "${CONDA_EXE:+$(dirname "$(dirname "$CONDA_EXE")")}" "$HOME/anaconda3" "$HOME/miniconda3" "$HOME/miniforge3"; do
    [ -n "$c" ] && [ -f "$c/etc/profile.d/conda.sh" ] && { source "$c/etc/profile.d/conda.sh"; break; }
  done
  if command -v conda >/dev/null 2>&1; then
    conda activate "$PYTHON_ENV" || { echo "ENV BROKEN: conda env '$PYTHON_ENV' cannot be activated"; exit 0; }
  fi
fi
if ! command -v python >/dev/null 2>&1 || ! python -c "import importlib.util as u, sys; sys.exit(any(u.find_spec(m) is None for m in ('torch', 'isaacsim', 'isaaclab', 'rsl_rl', 'goaldex')))" </dev/null >/dev/null 2>&1; then
  echo "ENV BROKEN: '$(command -v python || echo no python)' lacks torch / isaacsim / isaaclab / rsl_rl / goaldex; install the environment first"
  exit 0
fi
TOTAL=${TOTAL:-8000}; NUM_ENVS=${NUM_ENVS:-2048}; MINI_BATCHES=${MINI_BATCHES:-12}
RUN_GLOB=${RUN_GLOB:-'*local2048*'}; CS_TARGET=${CS_TARGET:-1.0}; CS_WINDOW=${CS_WINDOW:-50}
STALL_S=${STALL_S:-600}; MAX_RESTARTS=${MAX_RESTARTS:-5}; SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
# DEVICE=cuda:N picks the GPU through Isaac Lab's --device; CUDA_VISIBLE_DEVICES makes Isaac Sim warn
# "CUDA being in bad state" (Vulkan still enumerates every GPU, CUDA only the visible ones)
DEVICE=${DEVICE:-}; DEVICE_ARGS=${DEVICE:+--device $DEVICE}
SUP_LOG=logs/teacher_supervisor.log
restarts=0

latest_ckpt() {  # newest checkpoint by iteration number over all matching runs
  ls logs/rsl_rl/goaldex_teacher/$RUN_GLOB/model_*.pt 2>/dev/null |
    awk -F'model_' '{split($NF,a,/[_.]/); print a[1], $0}' | sort -n | tail -1 | cut -d' ' -f2-
}

while true; do
  if ! python -c "import torch; torch.zeros(1, device='${DEVICE:-cuda}')" >/dev/null 2>&1; then
    echo "GPU BROKEN: CUDA cannot initialize (driver needs a reboot); not restarting"; exit 0
  fi
  if [ -n "${ATTACH_PID:-}" ]; then  # adopt an already running training process (first round only)
    PID=$ATTACH_PID; L=$ATTACH_LOG; unset ATTACH_PID
    echo "[sup] $(date '+%F %T') attached to PID $PID, log $L" >> $SUP_LOG
  else
    CK=$(latest_ckpt)
    [ -n "$CK" ] || { echo "GAVE UP: no checkpoint matches logs/rsl_rl/goaldex_teacher/$RUN_GLOB/"; exit 0; }
    IT=$(basename "$CK" | sed 's/model_\([0-9]*\).*/\1/')
    TAG="local${NUM_ENVS}_from_it${IT}"; L="logs/teacher_${TAG}.log"
    nohup python -u scripts/train_teacher.py --headless $DEVICE_ARGS --num_envs "$NUM_ENVS" --num_mini_batches "$MINI_BATCHES" \
        --max_iterations "$TOTAL" --save_interval "$SAVE_INTERVAL" --resume "$CK" --run_name "$TAG" > "$L" 2>&1 &
    PID=$!
    echo "[sup] $(date '+%F %T') started PID $PID from $CK (restart $restarts), log $L" >> $SUP_LOG
  fi
  while true; do
    sleep 60
    hits=$(grep "Metrics/object_pose/consecutive_success" "$L" | tail -"$CS_WINDOW" | awk '{print $NF}')
    it=$(grep -o "Learning iteration [0-9]*" "$L" | tail -1 | awk '{print $3}')
    read -r n_cs mean_cs <<< "$(echo "$hits" | awk 'NF{s+=$1; n++} END{printf "%d %.3f", n, (n ? s/n : 0)}')"
    if [ "$n_cs" -ge "$CS_WINDOW" ] && awk -v m="$mean_cs" -v t="$CS_TARGET" 'BEGIN{exit !(m>=t)}'; then
      echo "SUCCESS at iter $it: mean CS over last $CS_WINDOW iters $mean_cs (PID $PID, log $L)"; exit 0
    fi
    if ! kill -0 $PID 2>/dev/null; then
      if [ "${it:-0}" -ge $((TOTAL - 1)) ]; then
        echo "EXITED (finished) at iter $it, mean CS over last $CS_WINDOW iters $mean_cs"; exit 0
      fi
      reason="died at iter ${it:-?} ($(grep -m1 -o 'PhysX error.*\|OutOfMemory.*\|RuntimeError.*' "$L" | cut -c1-120))"
      break
    fi
    age=$(( $(date +%s) - $(stat -c %Y "$L") ))
    if [ $age -gt "$STALL_S" ]; then
      reason="stalled at iter ${it:-?} (log silent ${age}s)"
      kill $PID; sleep 15; kill -9 $PID 2>/dev/null; sleep 5
      break
    fi
  done
  restarts=$((restarts + 1))
  echo "[sup] $(date '+%F %T') $reason" >> $SUP_LOG
  if [ $restarts -gt "$MAX_RESTARTS" ]; then echo "GAVE UP after $MAX_RESTARTS restarts; last: $reason"; exit 0; fi
done
