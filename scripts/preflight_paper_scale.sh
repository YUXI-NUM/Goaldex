#!/usr/bin/env bash
# Pre-flight checks on the large-GPU machine BEFORE the multi-day paper-scale runs.
#
#   bash scripts/preflight_paper_scale.sh            # single GPU
#   NGPU=2 bash scripts/preflight_paper_scale.sh     # also tests the 2-GPU student setup of [G] App. B.3
#   LOCAL=1 bash scripts/preflight_paper_scale.sh    # same checks at 8 GB scale (teacher 2048 envs, student 16 envs)
#   DEVICE=cuda:3 bash scripts/preflight_paper_scale.sh   # single-process steps on GPU 3 (--device, not CUDA_VISIBLE_DEVICES)
#   TEACHER_NGPU=4 TEACHER_ARGS="--num_envs 6144" bash scripts/preflight_paper_scale.sh
#       # shared GPUs: teacher via torchrun on 4 GPUs x 6144 envs (= 24576 in total, --num_envs is per GPU)
#   STUDENT_ARGS="--num_envs 320 --num_mini_batches 16 --masking_device cuda:3" DEVICE=cuda:3 bash scripts/preflight_paper_scale.sh
#       # single 24 GB GPU: half the paper's 640 student envs, same sequences per mini-batch
#
# Steps (each must print OK): env check, render check, forced goal-path tests, 30 PPO iterations at 24576 envs,
# 3 DAgger iterations at 640 envs, student evaluation smoke test. Logs go to logs/preflight/.
set -u
cd "$(dirname "$0")/.."
export OMNI_KIT_ACCEPT_EULA=YES
NGPU=${NGPU:-1}; TEACHER_NGPU=${TEACHER_NGPU:-1}
DEVICE=${DEVICE:-}; DEV=${DEVICE:+--device $DEVICE}   # torchrun steps pick GPUs by local rank instead
if [ "${LOCAL:-0}" = "1" ]; then
  TEACHER_ARGS="--num_envs 2048 --num_mini_batches 12"
  STUDENT_ARGS="--num_envs 16 --num_mini_batches 4 --masking_device cpu"
  EVAL_ENVS=16; MASK_DEV=cpu
else  # paper scale ([G] Tables 9 and 11 are the config defaults)
  TEACHER_ARGS=${TEACHER_ARGS:-}
  EVAL_ENVS=64; MASK_DEV=${DEVICE:-cuda:0}
  STUDENT_ARGS=${STUDENT_ARGS:-"--masking_device $MASK_DEV"}
fi
OUT=logs/preflight
mkdir -p "$OUT"
FAIL=0

run() {  # name, command...
  local name=$1; shift
  echo "=== $name"
  "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  local perr
  perr=$(grep -c "PhysX error\|PxgCudaDeviceMemoryAllocator\|CUDA error" "$OUT/$name.log")
  if [ $rc -ne 0 ] || [ "$perr" -ne 0 ]; then
    echo "    FAILED (exit $rc, PhysX errors $perr) -> $OUT/$name.log"; FAIL=1
  else
    echo "    OK"
  fi
}

run check_env      python scripts/tools/check_env.py --headless $DEV --num_envs 64
grep -q "CHECK PASSED" "$OUT/check_env.log" || { echo "    check_env did not pass"; FAIL=1; }
run render_check   python scripts/tools/render_check.py --headless $DEV --num_envs 10 --masking_device $MASK_DEV
run goal_train     python scripts/tools/test_goal_paths.py --headless $DEV --mode train
run goal_play      python scripts/tools/test_goal_paths.py --headless $DEV --mode play
grep -q "TEST PASSED" "$OUT/goal_train.log" && grep -q "TEST PASSED" "$OUT/goal_play.log" || { echo "    goal tests failed"; FAIL=1; }

# Teacher at paper scale ([G] Table 9: 24576 envs, 12 mini-batches)
if [ "$TEACHER_NGPU" -ge 2 ]; then
  run teacher_paper torchrun --nnodes=1 --nproc_per_node=$TEACHER_NGPU scripts/train_teacher.py --headless --distributed \
      $TEACHER_ARGS --max_iterations 30 --save_interval 10 --run_name preflight
else
  run teacher_paper python scripts/train_teacher.py --headless $DEV $TEACHER_ARGS --max_iterations 30 --save_interval 10 --run_name preflight
fi
grep -E "Computation|Iteration time" "$OUT/teacher_paper.log" | tail -2
TCKPT=$(ls -d logs/rsl_rl/goaldex_teacher/*_preflight 2>/dev/null | tail -1)/model_30.pt
[ -f "$TCKPT" ] || TCKPT=$(ls -t logs/rsl_rl/goaldex_teacher/*_preflight/model_*.pt 2>/dev/null | head -1)
echo "    teacher checkpoint for the student test: $TCKPT"

# Student at paper scale ([G] Table 11 / App. B.3: 640 envs, 32 mini-batches; 2 GPUs x 320 envs)
if [ "$NGPU" -ge 2 ]; then
  run student_paper torchrun --nnodes=1 --nproc_per_node=2 scripts/train_student.py --headless --distributed \
      --num_envs 320 --teacher "$TCKPT" --max_iterations 3 --save_interval 3 --masking_device $MASK_DEV --run_name preflight
else
  run student_paper python scripts/train_student.py --headless $DEV --teacher "$TCKPT" --max_iterations 3 --save_interval 3 \
      $STUDENT_ARGS --run_name preflight
fi
grep "^\[student it" "$OUT/student_paper.log" | tail -3
SCKPT=$(ls -t logs/student/goaldex_student/*_preflight/model_*.pt 2>/dev/null | head -1)
run eval_student   python scripts/eval_student.py --headless $DEV --checkpoint "$SCKPT" --num_envs $EVAL_ENVS --episodes_per_env 1 --max_steps 300 --masking_device $MASK_DEV
run eval_recon     python scripts/eval_student.py --headless $DEV --checkpoint "$SCKPT" --mode recon --teacher "$TCKPT" --recon_steps 50 --num_envs $EVAL_ENVS --masking_device $MASK_DEV

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ $FAIL -eq 0 ]; then echo "PREFLIGHT PASSED"; else echo "PREFLIGHT FAILED (see $OUT/)"; exit 1; fi
