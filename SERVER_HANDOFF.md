# 服务器交接说明（2026-11-30）

在训练服务器上接手 GoalDex 时，先读这份文件。它总结了截至 2026-11-30 本机上已经做过的工作和服务器的情况，并给出了接下来的步骤。项目背景和代码结构见 `README.md`、`CHANGELOG.md` 和 `docs/`。

**已定的方案：服务器上直接用现成的 regrind 环境，不升级 Isaac Lab，也不新建环境，改我们自己的代码去适配它。** regrind 里的 Isaac Lab 是 2.3.0，本机是 2.3.2。代码已经在本机改成两个版本都能跑（见第 3 节）。以后再改代码，也要保证两个版本都能跑：用 `try/except ImportError` 或 `getattr` 做兼容，不要删掉 2.3.2 的写法。

## 1. 项目现状

**项目**
- GoalDex（arXiv:2611.02171）的非官方复现，做成了 Isaac Lab extension。
- 机器人沿用 ViserDex 的 Allegro-Biotac 手。换成 TRON2 + Revo3 的想法已经放弃。

**复现原则**
- 论文里写明的严格照做。
- 推测的部分在代码和文档里标 `ASSUMPTION`。
- 不编造论文里没有的数据。
- 不做消融实验，目标是达到论文报告的效果。

**本机训练结果**（RTX 3070 8 GB，只能开 2048 个 env）
- 训练时 CS 在 22k–29k iter 达到峰值，约 1.03。之后学习率一直停在下限 1e-5，noise std 不断上涨，性能退化。
- 最好的 checkpoint 是 model_23000，3 个 seed 评估 CS 4.56 ± 2.37；论文是 122.96 ± 2.38。
- 推测原因是 mini-batch 只有论文的 1/12，梯度噪声太大。没有验证过。
- 本机的 checkpoint 已经全部删除，服务器上要从头训练。

## 2. 服务器上已确认的情况

| 项目 | 情况 |
|---|---|
| 登录 | `zengxiong@10.20.78.50`，没有 sudo |
| 系统 | Ubuntu 22.04.5；AMD EPYC 9554（128 核）；256 GB 内存 |
| GPU | 4 × RTX 4090 24 GB，驱动 550.163.01（CUDA 12.4）。和别人共用，**目前只有 3 号卡空闲** |
| 磁盘 | home 剩 69 GB，`/data` 剩 413 GB。`/data` 属于 root，每个人只能写自己的 `/data/<用户名>` |
| 项目位置 | `~/YUXI/Goaldex`（本机用 rsync 同步过来） |
| conda | `/home/zengxiong/superminicwork/.tools/miniconda3`，不在 PATH 里 |
| 环境 | `/data/zengxiong/RL_with_PE_20260916/envs/regrind` |
| 网络 | `.bashrc` 里把所有代理都设成了 `127.0.0.1:48031`，要靠 SSH 反向隧道才能用。只有装新包时才需要联网 |

**regrind 里的版本**
- Python 3.11.16、torch 2.7.0+cu128、isaacsim 5.1.0.0、numpy 1.26.0、rsl-rl-lib 3.0.1，这几项和本机一致。
- Isaac Lab 是源码安装的 v2.3.0（扩展版本 0.47.2），源码在 `/data/zengxiong/RL_with_PE_20260916/IsaacLab`。
  - 这份源码是 RL_with_PE 项目在用的，**不要改它**。
  - 只读不改，用它来查 2.3.0 的接口。
- goaldex 已经以 editable 方式装进了 regrind，指向 `~/YUXI/Goaldex/source/goaldex`。改代码立即生效，不用重装。

**regrind 的使用要点**
- 这个环境是从 `/data/amax/...` 搬过来的，`bin/pip` 这类脚本里写死了旧的解释器路径，直接运行会报 bad interpreter。**一律用 `python -m pip`。**
- 装 editable 包时要加 `--no-build-isolation`，否则 pip 会去联网下载 setuptools，没有隧道就会失败。

**每次登录先执行：**

```bash
source /home/zengxiong/superminicwork/.tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/zengxiong/RL_with_PE_20260916/envs/regrind
cd ~/YUXI/Goaldex && export OMNI_KIT_ACCEPT_EULA=YES TERMINFO=/usr/share/terminfo && unset CUDA_VISIBLE_DEVICES
```

## 3. 兼容 Isaac Lab 2.3.0：本机已改完，服务器上只需验证

代码已经在本机改成 Isaac Lab 2.3.0 和 2.3.2 都能跑，详见 `CHANGELOG.md` [0.3.3] 的 "Isaac Lab 2.3.0 兼容" 一节和 [0.3.5]。一共改了五处：

1. `get_current_stage`：2.3.0 里没有 `isaaclab.sim.utils.stage`，导入失败时改从 `isaacsim.core.utils.stage` 导入。
2. `randomize_object_scale`：根图层上还没有 `xformOp:scale` 时，原代码把完整路径当成属性名，导致报错。现在改为正确的属性名，值的类型沿用物体 USD 里原有的类型，scale 追加到原有的 xformOpOrder 末尾（Cube 用的是 `rotateZYX`）。
3. `random_object_impulses`：2.3.0 没有 `permanent_wrench_composer`，此时改用 `set_external_force_and_torque`。两者都在世界坐标系下施力，效果一样。
4. `supervise_teacher.sh` 和 `preflight_paper_scale.sh` 新增 `DEVICE=cuda:N`，用 `--device` 选卡。
5. 掉落惩罚（[0.3.5]）：2.3.0 的 `TerminationManager.get_term()` 返回的是上一回合的终止记录，重置后不清零，Isaac Lab 自带的 `is_terminated_term` 因此会在掉落后的下一回合每步都扣分。奖励改用 `mdp.termination_term_penalty`。**以后写代码不要在奖励或统计里直接用 `termination_manager.get_term()`**；确实要用，就和当前步的 `terminated | truncated` 取与。0.3.5 之前在服务器上训练的教师需要重新训练。

**本机的验证方式**：新建了一个和 regrind 对齐的 conda 环境 `env_isaaclab230`。

- Isaac Lab：v2.3.0，与服务器同一个 commit `3c6e67bb`，同样是 editable 源码安装。
- 其他包：按 [docs/env/regrind_freeze_2026-11-30.txt](docs/env/regrind_freeze_2026-11-30.txt) 对齐，两边都有的包版本全部一致。

在这个环境（2.3.0）和原来的 `env_isaaclab`（2.3.2）里，下面这些测试都通过了：

- `LOCAL=1 DEVICE=cuda:0` 模式下的 preflight 全流程：check_env、3DGS 渲染、目标切换测试（训练和评估两种模式）、教师训练 30 iter、学生训练 3 iter、学生评估、重建评估。
- 教师评估。
- 看门狗从 checkpoint 续训：学习率和课程状态都正确恢复。
- 物体缩放：USD 上的 scale 和世界变换都等于基准 × 随机系数，5 个物体都对。
- 外力：确实作用到了物体上。

### 3.1 在服务器上验证

先在本机把代码同步过去：

```bash
rsync -avhP --exclude '__pycache__/' --exclude '*.egg-info/' /home/momo/Goaldex zengxiong@10.20.78.50:~/YUXI/
```

再在服务器上跑下面这些（先执行"每次登录先执行"那三行）。服务器上还没有学生阶段要用的 gsplat，所以这里只验证教师相关的部分：

```bash
python scripts/tools/check_env.py --headless --device cuda:3 --num_envs 64 2>&1 | tail -5             # 要看到 CHECK PASSED
python scripts/tools/test_goal_paths.py --headless --device cuda:3 --mode train 2>&1 | tail -3         # 要看到 TEST PASSED
python scripts/tools/test_goal_paths.py --headless --device cuda:3 --mode play 2>&1 | tail -3          # 要看到 TEST PASSED
python -u scripts/train_teacher.py --headless --device cuda:3 --num_envs 2048 --max_iterations 5 --save_interval 5 --run_name compat_smoke 2>&1 | grep -E "Learning iteration|PhysX error|Traceback"
python -u scripts/eval_teacher.py --headless --device cuda:3 --checkpoint "$(ls -d logs/rsl_rl/goaldex_teacher/*_compat_smoke | tail -1)/model_4.pt" --num_envs 16 --episodes_per_env 1 2>&1 | grep -E '"num_episodes"|Traceback'
```

- 第一次运行时，日志里有一条 "external wrench frame has been changed from False to True"。这是预期的警告，不用处理。
- 如果还有别的报错：先在本机的 `env_isaaclab230` 里复现，修好后在两个环境里都重跑 preflight，再同步到服务器。
- 不要改 `/data/zengxiong/RL_with_PE_20260916/IsaacLab` 的源码。

### 3.2 学生阶段（等教师训练好以后再做）

学生阶段需要 gsplat 1.5.3，要在服务器上从源码编译：

- 编译参数：`TORCH_CUDA_ARCH_LIST=8.9`。
- 前提：服务器上要有 CUDA 12.x 的 nvcc，还要先打通网络隧道。

单卡跑学生时，遮挡表要放到同一张卡上：`--masking_device cuda:3`。论文用的是 640 个 env，单张 4090 大概率放不下，可以先试 `--num_envs 320 --num_mini_batches 16`。

## 4. 训练教师（单卡，3 号卡，在 tmux 里跑）

**优先用论文的规模**：24576 个 env，12 个 mini-batch。

```bash
nohup python -u scripts/train_teacher.py --headless --device cuda:3 --num_envs 24576 --num_mini_batches 12 \
  --save_interval 200 --run_name local24576 > logs/teacher_local24576.log 2>&1 &
```

启动后检查日志，下面这条命令的结果必须是 0：

```bash
grep -c "PhysX error\|OutOfMemory" logs/teacher_local24576.log
```

**看门狗**：看门狗已经支持 `DEVICE` 选卡，可以把上面这个训练进程交给它管理。训练卡死或崩溃时，它会自动从最新的 checkpoint 续训，并且始终用 3 号卡：

```bash
DEVICE=cuda:3 PYTHON_ENV=none TOTAL=20000 NUM_ENVS=24576 MINI_BATCHES=12 RUN_GLOB='*local24576*' CS_TARGET=1e9 SAVE_INTERVAL=200 \
  ATTACH_PID=<训练进程 PID> ATTACH_LOG=logs/teacher_local24576.log bash scripts/tools/supervise_teacher.sh
```

**显存放不下时**
- 判断：上面的 grep 结果不是 0，或者显存接近 24 GB。
- 换用 `--num_envs 12288 --num_mini_batches 6 --run_name local12288`。这样每个 mini-batch 的样本数和论文一样（ASSUMPTION）。规则是：总 env 数 ÷ mini-batch 数 = 2048。
- 看门狗的 `NUM_ENVS`、`MINI_BATCHES`、`RUN_GLOB` 也要跟着改。

**续训**：加上 `--resume logs/rsl_rl/goaldex_teacher/<run>/model_XXXX.pt`。学习率和课程状态都存在 checkpoint 里，会一起恢复。

**训练总长**：默认 20000 iter。论文没有给出这个数，是 ASSUMPTION。

**评估**：要跑 3 个 seed。

```bash
for s in 0 1 2; do python scripts/eval_teacher.py --headless --device cuda:3 --checkpoint <teacher.pt> --seed $s; done
python scripts/tools/aggregate_eval.py logs/rsl_rl/goaldex_teacher/<run>/eval_model_XXXX_seed*.json   # 论文：122.96 ± 2.38
```

## 5. 注意事项

- **选卡**：用 `--device cuda:3`，不要设 `CUDA_VISIBLE_DEVICES`。设了以后 Isaac Sim 会报 "CUDA being in bad state"，并且可能崩溃。
- **numpy**：必须保持 1.26.0。装别的包都加 `--no-deps`。
- **PhysX 显存不足时不会退出**：只打印错误，仿真冻结，但训练照样在跑，曲线看起来也正常。所以汇报任何结果之前，先用 `grep "PhysX error"` 检查日志。
- **Isaac Sim 会静默卡死**：进程还在，GPU 却是空闲的。要看日志文件的修改时间来判断训练是否还在进行，不能只看进程在不在。
- **结束进程**：用 `kill <PID>`。不要用宽泛的 `pkill -f`，服务器上还有别人的进程。
- **评估要跑 3 个 seed**：GPU 上的 PhysX 计算本身不确定，同一个 seed 重跑结果也不一样。
- **checkpoint 大小**：教师每个约 88 MB，学生每个约 800 MB。
