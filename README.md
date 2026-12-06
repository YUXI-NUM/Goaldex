# GoalDex（非官方复现）

复现 *GoalDex: Learning Image-Goal-Conditioned Policies for Dexterous In-Hand Manipulation*（arXiv:2611.02171, CoRL 2026）。官方代码尚未公开。

- 复现规格、来源标注与所有 `ASSUMPTION`：[docs/REPRO_SPEC.md](docs/REPRO_SPEC.md)
- 进度与版本记录：[CHANGELOG.md](CHANGELOG.md)

## 当前状态

| 阶段 | 状态 |
|---|---|
| 1. 复现规格表 | ✅ |
| 2. 框架 + 特权教师（PPO） | ✅ 代码完成，可训练；本机 2048 envs 训练中 |
| 3. 视觉学生 + online DAgger | ✅ 代码完成，端到端冒烟测试通过；等教师收敛后再正式蒸馏 |

## 环境

- IsaacSim 5.1 / Isaac Lab 2.3.2 / rsl-rl-lib 3.0.1 / Python 3.11（本机 conda env `env_isaaclab`）
- 资产：HuggingFace `leggedrobotics/ViserDexSplats`（**CC BY-NC 4.0**，仅非商业用途），放在 `data/ViserDexSplats/`。也可以设置 `GOALDEX_DATA_DIR=<.../assets_data>` 指向其他位置。

```bash
source $HOME/anaconda3/etc/profile.d/conda.sh && conda activate env_isaaclab
pip install -e . --no-deps
export OMNI_KIT_ACCEPT_EULA=YES
```

下载资产：`huggingface_hub.snapshot_download` 走代理不稳定，所以 `data/` 是用 curl 逐个文件下载的。学生阶段还需要 2.7 GB 的 `masking_data/masking_data.pt`（手部遮挡表）。

学生阶段额外依赖（**一律加 `--no-deps`**，避免把 Isaac Sim 需要的 numpy 1.26 升级掉）：

```bash
pip install --no-deps kornia kornia_rs jaxtyping wadler-lindig ninja "plyfile==1.0.3"   # plyfile>=1.1 要求 numpy>=2
# gsplat 1.5.3（[R] 固定的版本）没有 torch 2.7/cu128 的预编译 wheel，需要源码编译，要用和 torch 相同版本的 CUDA 12.8 nvcc。
# 本机没有系统 CUDA，就用 NVIDIA redist 包（cuda_nvcc / cuda_cudart / cuda_cccl 12.8）解压到 ~/.local/cuda-12.8，
# 再把 env 里 nvidia/{cublas,cusparse,cusolver,curand,cuda_runtime}/include 下的头文件软链进去。
CUDA_HOME=$HOME/.local/cuda-12.8 PATH=$HOME/.local/cuda-12.8/bin:$PATH TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=4 \
  pip install --no-deps --no-build-isolation --no-binary gsplat gsplat==1.5.3
```

## 运行

```bash
# 环境自检：观测维度 vs [G] Table 8、各 DR 值、奖励/终止活动
python scripts/tools/check_env.py --headless --num_envs 64

# 教师训练
python scripts/train_teacher.py --headless                       # 论文规模：24576 envs，12 个 mini-batch
python scripts/train_teacher.py --headless --num_envs 4096 --num_mini_batches 24   # 8 GB 显卡可用的规模

# 教师评估（[G] §4 协议：64 envs，每个 env 2 个 episode，阈值 0.4 rad，用 --seed 区分不同 seed）
python scripts/eval_teacher.py --headless --checkpoint logs/rsl_rl/goaldex_teacher/<run>/model_<it>.pt --seed 0

# 训练曲线
tensorboard --logdir logs/rsl_rl/goaldex_teacher

# 学生：3DGS 渲染自检（splat 与物理几何是否对齐、手部遮挡、耗时）-> outputs/render_check/grid.png
python scripts/tools/render_check.py --headless --num_envs 10

# 学生：online DAgger 蒸馏
python scripts/train_student.py --headless --teacher <teacher model_*.pt>                       # 论文规模：640 envs，32 个 mini-batch
python scripts/train_student.py --headless --teacher <teacher.pt> --num_envs 16 --num_mini_batches 4   # 8 GB 显卡（峰值约 3.3 GB）

# 学生评估（[G] §4：预测"完成"连续 3 步且真值误差 < 0.4 rad 才算成功；报告 CS / TTS / F1 / 预测失败率）
python scripts/eval_student.py --headless --checkpoint logs/student/goaldex_student/<run>/model_<it>.pt --seed 0
# 重建误差（由教师执行动作，[G] Table 2-3 的口径）
python scripts/eval_student.py --headless --checkpoint <student.pt> --mode recon --teacher <teacher.pt>
```

### 在大显存卡上按论文规模跑（推荐流程）

```bash
bash scripts/preflight_paper_scale.sh              # 先做预检；双卡加 NGPU=2。必须输出 PREFLIGHT PASSED
python scripts/train_teacher.py --headless --run_name paper          # 教师：24576 envs（[G] Table 9）
#   多卡：torchrun --nproc_per_node=2 scripts/train_teacher.py --headless --distributed --num_envs 12288
for s in 0 1 2; do python scripts/eval_teacher.py --headless --checkpoint <teacher.pt> --seed $s; done
python scripts/tools/aggregate_eval.py logs/rsl_rl/goaldex_teacher/<run>/eval_model_XXXX_seed*.json     # 目标：CS 122.96 ± 2.38

torchrun --nproc_per_node=2 scripts/train_student.py --headless --distributed --num_envs 320 \
    --teacher <teacher.pt> --masking_device cuda:0 --run_name paper                      # [G] B.3：2×H100，每卡 320
#   单卡等价写法：python scripts/train_student.py --headless --teacher <teacher.pt> --masking_device cuda:0
for s in 0 1 2; do python scripts/eval_student.py --headless --checkpoint <student.pt> --seed $s; done
python scripts/tools/aggregate_eval.py logs/student/goaldex_student/<run>/eval_student_seed*.json   # 目标：CS 77.30、F1 0.921、预测失败率 8.80 %
for s in 0 1 2; do python scripts/eval_student.py --headless --checkpoint <student.pt> --mode recon --teacher <teacher.pt> --seed $s; done
```

`--max_iterations` 指的是**总迭代数**。中断后用 `--resume <ckpt>` 接着训练，课程状态和 β 都会一并恢复。

训练脚本会监听 PhysX 报错：仿真一旦出错就中止，并保存最后一个有效的 checkpoint（`model_<it>_physx_abort.pt`），可以换小一点的 `--num_envs` 后用 `--resume` 接着训练。

注册的任务：

| 任务 | 用途 |
|---|---|
| `GoalDex-Teacher-Allegro-v0` | 训练 |
| `GoalDex-Teacher-Allegro-Play-v0` | 评估：去掉 50 次成功的上限，课程量固定为终值，阈值 0.4 rad |
| `GoalDex-Student-Allegro-v0` | 学生蒸馏：教师观测 + 3DGS 当前图/目标图 + 辅助目标（q_rel、d_θ） |
| `GoalDex-Student-Allegro-Play-v0` | 学生评估：成功由评估脚本判定（预测完成 + 真值），关闭增强和延迟 |

## 代码结构

```
source/goaldex/goaldex/
  assets/            Allegro-Biotac 手配置、5 物体 USD 路径
  tasks/inhand/
    teacher_env_cfg.py   场景 / 观测 (207 维) / 奖励 / 终止 / DR / 课程
    mdp/                 commands(目标朝向) actions(EMA+延迟) events(DR, 记录采样值) observations
                         rewards terminations curriculums spawners(多物体 + 类别标记)
                         student_observations(3DGS 当前图/目标图、q_rel^cam、d_θ)
    student_env_cfg.py   学生环境（在教师环境上加图像组和辅助目标组）
    agents/rsl_rl_teacher_cfg.py   PPO 超参 ([G] Table 9)
    agents/student_cfg.py          DAgger 超参与学生网络尺寸 ([G] Table 11)
  renderer/          多物体 3DGS 渲染（视图矩阵缩放）、splat 增强、图像增强、手部遮挡（移植自 [R]，BSD-3）
  learning/teacher_actor_critic.py 教师网络（goal/state 编码器 + 1024×4 MLP）
  learning/student_policy.py       学生网络（双 ResNet-34 + GRU + 动作/重建/完成三个头）
  learning/online_dagger.py        online DAgger（β 混合、TBPTT、L_BC + 0.2 L_recon + 0.1 L_cont）
  utils/physx_guard.py             PhysX 报错时中止训练
scripts/  train_teacher.py  eval_teacher.py  train_student.py  eval_student.py  preflight_paper_scale.sh
          tools/{check_env.py, inspect_usd.py, summarize_tb.py, render_check.py, test_goal_paths.py, aggregate_eval.py}
third_party/ViserDex/  官方 ViserDex 代码 @937d533（BSD-3），仅作参照；用到的部分已移植进 renderer/
```
