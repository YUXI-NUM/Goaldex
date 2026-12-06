## [0.3.5] - 2026-12-04
### Fixes
- **掉落惩罚在重置后仍然生效（只在 Isaac Lab 2.3.0 上出现，即服务器的 regrind 环境）**：用户在服务器上发现，物体掉落、环境重置之后，下一回合仍然每一步都被扣掉落惩罚。
  - 原因：奖励项 `object_dropped` 用的是 Isaac Lab 自带的 `is_terminated_term`，它读 `TerminationManager.get_term()`。2.3.0 里 `get_term()` 返回的 `_term_dones` 是"上一回合因为什么终止"的记录：只有某个终止项触发时，对应那一行才会被改写，重置和之后的步都不会清零。所以掉落一次之后，`get_term("object_dropped")` 会一直是 True，直到这个 env 因为别的原因再终止一次。另外，同一步有两个终止项同时触发时，2.3.0 只记录后一个。2.3.2 已经修好了：`get_term()` 返回当前步的值，"上一回合"的统计改放在 `_last_episode_dones`。
  - 修复：新增 `mdp.termination_term_penalty`（`mdp/rewards.py`），接口和 `is_terminated_term` 一样，但不读 `get_term()`，而是在当前状态上重新计算终止函数。`ManagerBasedRLEnv.step` 里奖励计算紧跟在终止计算之后、重置之前，所以算出来的就是这一步的真实值，和 Isaac Lab 版本无关。只支持函数形式的终止项，类形式的会直接报错，避免重复调用改变它的内部状态。`teacher_env_cfg.py` 的 `object_dropped` 奖励改用它，权重 −10 不变。
  - `scripts/tools/check_env.py` 统计各终止项次数时，改为用当前步的 `terminated | truncated` 过滤，原来在 2.3.0 上会重复计数。`eval_teacher.py`、`eval_student.py` 只在 env 结束的那一步读 `get_term()`，此时 2.3.0 的值也是对的，所以没改；只是两个终止项同时触发时，2.3.0 上记录的终止原因是后一个。
- 验证（2.3.0 和 2.3.2 都测了）：强制 8 个 env 掉落，再跑 30 步。
  - 2.3.0：原来的 `is_terminated_term` 在这 30 步里对这 8 个 env 每一步都扣分（240/240），新的扣 0 次；所有 env、所有步上，新的值都等于"原来的值 × 当前步是否结束"，没有不一致。
  - 2.3.2：新旧两种写法的值逐步、逐 env 完全一致。
  - 两个版本的 `check_env` 都输出 CHECK PASSED，日志里没有 PhysX error。
- **影响**：在服务器的 2.3.0 环境上，用 0.3.5 之前的代码训练出来的教师，奖励是错的，应该用新代码从头重新训练。本机之前的训练都在 2.3.2 上，不受影响。

## [0.3.4] - 2026-12-02
### Fixes
- **`joint_work`（`mdp/rewards.py`）**：修复绝对值位置 bug，由 `abs(sum(τ * q̇))` 改为 `sum(abs(τ * q̇))`，对齐 [V] Table IX 的 `Σ|τ·q̇|`，避免不同关节的正负功相互抵消。
- **`object_distance_l2`（`mdp/rewards.py`）**：由平方距离 `sum((p_obj - p_goal)²)` 改为不平方的欧氏距离 `norm(p_obj - p_goal, p=2)`，对齐 [V] Table IX 的 `‖p_robot − p_obj‖₂` 与 Isaac Lab `track_pos_l2` 惯例。

## [0.3.3] - 2026-11-30
### Fixes
- **外力冲击 DR（`mdp/events.py` `random_object_impulses`）**：去掉错误多乘的 `g = 9.81` 系数，改为 DeXtreme 风格的 `N(0,1)³ × m × force_scale`（`force_scale=2.0` → 每轴 std 2.0 m/s² ≈ 0.2G），并将衰减改为 `decay=0.5 / POLICY_DT`（半衰期 1 步 ≈ 33 ms），使其真正表现为 [V] Table XI 所述的短时脉冲（Impulse），而非此前持续 ~5.5 秒的 ~3.2G 强外力。
- **性能课程调度（`mdp/curriculums.py` `performance_curriculum`）**：引入热身死区 `cs_start=2.0` 和惩罚项二次凸斜坡 `penalty_power=2.0`（`penalty_scale = progress²`），延迟和窗口仍随 `progress` 线性变化，终值保持与 [V] Table IX 完全一致。解决此前从 `CS=0` 线性起步导致 `progress=1.68%` 时正则惩罚就压过 `orientation_tracking`、触发 [V] Fig. 5 所述保守崩塌的问题。checkpoint 读写保持向后兼容。

### Isaac Lab 2.3.0 兼容（服务器 regrind 环境）
- 用户决定：服务器上直接用现成的 regrind 环境（Isaac Lab v2.3.0，commit `3c6e67bb`，扩展版本 0.47.2，源码 editable 安装），不升级 Isaac Lab。代码改成 **2.3.0 和 2.3.2 都能跑**：新写法保留，旧版本走兼容分支。
- `mdp/events.py`、`mdp/spawners.py`：`get_current_stage` 先从 `isaaclab.sim.utils.stage` 导入（2.3.1 起才有这个模块），导入失败就改用 `isaacsim.core.utils.stage`。
- `mdp/events.py` `randomize_object_scale`：修复一个从 Isaac Lab `randomize_rigid_body_scale` 照抄过来的 bug。
  - 原写法在根图层还没有 `xformOp:scale` 时，把完整属性路径当成属性名，USD 会报错。2.3.2 生成物体时会先写好这个属性，所以本机一直没触发；2.3.0 不写，环境一创建就失败。
  - 现在拆成 `_composed_scale_info` 和 `_author_scale` 两个函数：属性名改用 `xformOp:scale`；值的类型沿用原属性（float3 或 double3）；scale 追加到原有的 xformOpOrder 末尾，不再写死成 translate / orient / scale，因为 RSLCube_0p9.usd 用的是 `rotateZYX`。
- `mdp/events.py` `random_object_impulses`：优先用 `permanent_wrench_composer.set_forces_and_torques`（2.3.1 起才有），没有时改用 `set_external_force_and_torque`。两者都在世界坐标系施力，力会一直生效，直到下次改写。
  - 2.3.0 第一次调用时会打印一次 "external wrench frame has been changed from False to True"，这是预期行为，因为我们从默认的局部坐标系切换到了世界坐标系。
- `supervise_teacher.sh`、`preflight_paper_scale.sh`：新增 `DEVICE=cuda:N`，通过 Isaac Lab 的 `--device` 选卡。不用 `CUDA_VISIBLE_DEVICES`：设了它以后 Isaac Sim 会报 "CUDA being in bad state"，并提示可能崩溃。preflight 在设置了 `DEVICE` 时，手部遮挡表也放到同一张卡上。
- 本机新增 conda 环境 `env_isaaclab230`，作为服务器环境的镜像：
  - 由 `env_isaaclab` 克隆而来，Isaac Lab 换成 `/home/momo/IsaacLab-2.3.0` 的 editable 安装（与服务器同一 commit），并按服务器的 `pip freeze`（[docs/env/regrind_freeze_2026-11-30.txt](docs/env/regrind_freeze_2026-11-30.txt)）对齐了全部共同包的版本。
  - 仍有差异的包：服务器上的私有包 `regrind`、`dynamic_pose` 本机没有；本机多出的 59 个包保留，其中包括学生阶段要用的 gsplat、plyfile。
- 验证：
  - 在 `env_isaaclab230`（2.3.0）上，`LOCAL=1` 模式的 preflight 全部通过，包括 check_env、render_check、goal_train/play、教师 30 iter、学生 3 iter、eval_student、eval_recon。
  - 在 2.3.0 上另外跑了：教师评估；看门狗带 `DEVICE` 从 checkpoint 续训到 TOTAL 后正常退出，学习率和课程状态都恢复了。
  - 在 `env_isaaclab`（2.3.2）上，`LOCAL=1 DEVICE=cuda:0` 模式的 preflight 全部通过（回归测试）。改完 `DEVICE` 以后，又在 2.3.0 上用同样的参数重跑了一遍，也全部通过。8 个步骤都确认用的是 `--device`。
  - 单独测试，2.3.0 和 2.3.2 都通过：5 个物体在 USD 上的 scale 和世界变换都等于基准值 × 随机系数（Cube 的基准是 0.9）；外力确实作用到了物体上（\|F\| 约 3.3 N，\|Δv\| 约 2.4–2.7 m/s）。

### Notes & Caveats
- 按用户要求删除了 `logs/` 下的全部 checkpoint（1194 个，109 GB，包括 model_23000），评估 JSON、TensorBoard 曲线和文本日志都保留。之后的训练要从头开始。
- `supervise_teacher.sh` 的 `SAVE_INTERVAL` 默认值从 50 改为 1000。
- `supervise_teacher.sh` 可以在其他机器上用了：会依次在 `$CONDA_EXE`、`~/anaconda3`、`~/miniconda3`、`~/miniforge3` 中查找 conda；`PYTHON_ENV=none` 时直接使用当前 PATH 里的 python（例如已经激活的 venv）。启动前检查 torch、isaacsim、isaaclab、rsl_rl、goaldex 是否都已安装，缺了就输出 `ENV BROKEN` 并退出。以前缺少 python 时会被误报成 `GPU BROKEN`。
- `preflight_paper_scale.sh` 新增 `TEACHER_ARGS`、`TEACHER_NGPU` 和 `STUDENT_ARGS` 三个环境变量，教师可以用 torchrun 多卡做预检（例如 4×6144 envs），适合不能单卡放下 24576 envs 的共享 GPU。

## [0.3.2] - 2026-11-22
### Features
- `eval_teacher.py`：结果文件改名为 `eval_<checkpoint>_seed<N>.json`，同一 run 目录下评估多个 checkpoint 不再互相覆盖；输出新增每个 episode CS 的 std 和 median。

### Notes & Caveats
- 本地教师（2048 envs）训练到 50000 iter，没有发生卡死或重启。
  - 训练时 CS 在 22k–29k 达到平台期，约 1.03，之后降到 0.79。
  - 整段学习率停在下限 1e-5，noise std 从 0.50 升到 0.74，entropy 从 9.7 升到 12.2。
- 评估（[G] §4，3 个 seed × 128 episodes）：
  - CS 在 1.35–4.56 之间，所有 checkpoint 的 median 都是 0。
  - 均值几乎完全来自 Globe。
  - 论文是 122.96 ± 2.38，差两个数量级。
- 用户要求续训到 100000 iter（2026-11-25 完成，无重启）。
  - 训练 CS 从 0.74（50k）降到 0.40（95k–100k）。
  - noise std 从 0.77 升到 1.13，超过了初始值 1.0。
  - 课程进度从 0.030 降到 0.016。
- 3 seed 评估：model_60000 为 0.96 ± 0.62，model_75000 为 0.81 ± 0.40，model_99999 为 1.14 ± 0.23。都低于 model_23000（4.56 ± 2.37），30k 之后的训练没有带来提升。
- 同一个 seed 重跑结果不同（model_23000 seed 0：0.46 和 2.97），说明 GPU PhysX 不确定，单个 seed 的数字不可靠。

## [0.3.1] - 2026-11-18
### Features
- 修复：教师 checkpoint 现在会保存 adaptive learning rate，续训时恢复；新增 `--resume_lr` 参数手动指定。
- `scripts/tools/supervise_teacher.sh`：本地训练看门狗，用于无人值守的长时间训练。
  - 每次启动前先确认 CUDA 能用。
  - 从最新的 checkpoint 续训。
  - 日志超过 10 分钟不更新就判定卡死，结束进程后自动续训，最多重启 5 次。
  - 最近 50 个 iter 的平均 CS ≥ 1 时退出，训练进程继续运行。
    - 不用单个 iter 判定：CS 平均在 0.6 左右时，单个 iter 也有约 7% 的概率 ≥ 1。
  - 可以用 `ATTACH_PID` / `ATTACH_LOG` 接管已经在跑的训练；`SAVE_INTERVAL` 控制 checkpoint 间隔（默认 1000）。
  - 起因：2026-11-18 Isaac Sim 进程在 iter 5380 静默死锁，进程还在、GPU 空闲，只检查 PID 的监控没有发现。
- `scripts/tools/diag_teacher_kl.py`：PPO 的 KL / 学习率诊断工具。它会分别测量归一化器漂移造成的 KL、单步 Adam 的 KL、各观测项归一化后的幅值，以及真实 update 中每个 mini-batch 的 KL 和学习率轨迹。

### Design Rationale
- rsl_rl 3.0.1 不保存 `alg.learning_rate`，续训时会从 1e-3 重新开始。实测：
  - 对已经训练过的 1024×4 actor，续训后第一个 epoch 的 KL 达到 15–22，相当于一次破坏性更新。
  - 本地这次教师训练续训过 4 次，每次都受到了影响。
- 论文的 PPO 超参（lr 1e-3、adaptive、desired KL 0.01）保持不变。实测从头训练时：
  - 第一步 KL 约 0.39；
  - 13 个 mini-batch 后学习率降到 rsl_rl 的下限 1e-5；
  - 之后每次 update 的 KL 约 0.006–0.02，在目标值附近。
  - 所以 TensorBoard 上学习率长期停在 1e-5，是 1024 宽网络对参数很敏感导致的，adaptive 调度本身工作正常，不是 bug。

### Notes & Caveats
- 0.3.1 之前保存的 checkpoint 里没有学习率，续训时需要传 `--resume_lr`。

## [0.3.0] - 2026-11-18
### Features
- 多卡训练：教师接入 rsl_rl 原生的多卡模式；学生 DAgger 自己实现数据并行（梯度 all-reduce、归一化统计量同步、只有 rank 0 写日志），按 [G] B.3 用 `torchrun --nproc_per_node=2 … --num_envs 320` 启动。
- 教师 checkpoint 里保存课程状态，中断后接着训练时恢复；`--max_iterations` 统一改为总迭代数。
- `scripts/tools/aggregate_eval.py`：把 3 个 seed 的评估结果汇总成 mean ± std。
- `scripts/tools/test_goal_paths.py`：强制触发训练时的自动换目标和评估时的外部成功 / 预测失败分支，检查 CS、TTS、换目标和目标图重新渲染。两种模式都已通过。
- `scripts/preflight_paper_scale.sh`：大卡上的预检脚本，包括环境自检、渲染、目标路径测试、24576 envs 的 PPO 和 640 envs 的 DAgger 短跑、评估冒烟测试。

### Design Rationale
- 不做消融实验（用户决定），其余部分逐条对照 [G] App. B 和 Table 8–11 复核，见 REPRO_SPEC §11。
- Robot scale 保持为 1：[R] 官方代码不随机化它，两篇论文也都没给范围。

### Notes & Caveats
- 学生多卡模式下，"32 个 mini-batch"按每卡理解（ASSUMPTION），每个优化步的有效批量与单卡 640 envs 相同。
- 多卡代码路径在本机（单卡）无法实测，需要在大卡上用 `NGPU=2 bash scripts/preflight_paper_scale.sh` 验证。

## [0.2.0] - 2026-11-18
### Features
- 视觉学生 ([G] §3.3–3.4, App. B.2–B.4, Table 10–11)：
  - `renderer/`：多物体 3DGS 批量渲染（每个 env 可以是不同物体，逐轴尺度通过 `V·S` 施加）；从 [R] 移植了 13 项 splat 增强（改为每个 env 独立采样）、ISO 噪声、motion blur、binary opening，以及查表式手部遮挡。
  - 学生环境 `GoalDex-Student-Allegro-v0` / `-Play-v0`：输出当前图和目标图（uint8，2×3×120×120）、q_rel^cam 和 d_θ；目标图在每次换目标时重新渲染；视觉延迟实现为零阶保持。
  - 学生网络：两个独立的 ResNet-34（ImageNet 初始化，BN 冻结），加 VisMLP、PropMLP、2 层 GRU（512）、LatentEnc + FeatureEnc 的 skip 连接，以及动作、重建（87 维）、完成判定（q̂_rel）三个头。共 66.6 M 参数。
  - Online DAgger：β 混合（0.9，每轮乘 0.995），45 步 TBPTT，损失为 L_BC + 0.2 L_recon + 0.1 L_cont（α=2.5）；重建目标用教师的 running mean/std 归一化。
  - `eval_student.py`：按 [G] §4 的协议统计 CS、TTS、F1 和预测失败率，并给出各物体的分项；`--mode recon` 在教师执行的 rollout 上评估重建误差。
  - `GoalOrientationCommand` 新增 `external_success` 模式，由评估脚本决定何时算成功、何时换目标。
- `utils/PhysXErrorGuard`：PhysX 一报错就中止训练，教师和学生的训练脚本都接入了；教师每次 PPO 更新后释放 PyTorch 的显存缓存。
- `scripts/tools/render_check.py`：检查 splat 与物理几何是否对齐、遮挡和图像网格，并测量渲染耗时。

### Design Rationale
- **不安装 ViserDex 包，而是移植需要的部分**：它的 `setup.py` 会把 numpy 升到 1.26.4、gsplat 固定为 1.5.3，而且它的相机类是"单物体 SensorBase"，不支持多物体和逐 env 缩放。需要的增强、遮挡和相机参数（约 300 行）带上出处一起移植过来，同时可以改成每个 env 独立采样。
- **渲染放在观测项里，不放在网络里**：这样存进 rollout 的就是学生实际看到的图像（已经增强和延迟过），训练时重放同样的输入，TBPTT 才是一致的。
- **自己写 DAgger，不用 rsl_rl 的 `Distillation`**：后者没有 β 混合、没有辅助损失，也不支持图像输入。
- **gsplat 用源码编译**：没有 torch 2.7/cu128 的 wheel，conda 的 defaults 源经代理连不上，cu12 的 nvcc pip 包里也没有 nvcc 可执行文件，所以从 NVIDIA redist 包拼出一个 CUDA 12.8 工具链来编译。

### Notes & Caveats
- **教师训练：4096 envs 在 8 GB 卡上跑不稳**。第 1 次在第 139 iter PhysX 显存申请失败，仿真冻结，但训练又空转了约 1400 iter，曲线看起来正常；第 2 次在第 87 iter 报 OOM。现在改用 2048 envs，并从第 50 iter 的 checkpoint 接着训练。0.1.0 报告里第 155 iter 的数字（掉落 23%）是冻结之后的假数据，**作废**。
- 手部遮挡表放在 CPU 内存里（约 2.7 GB）；大显存的卡可以设 `masking_storage_device="cuda:0"`。
- 学生的冒烟测试只验证了流程（用的是第 50 iter 的教师和 3 个 DAgger iter），**不代表任何性能**。
- 曾因 `pip install plyfile` 把 numpy 意外升到了 2.4.6，已恢复为 1.26.0，并把 plyfile 固定在 1.0.3。

## [0.1.0] - 2026-11-18
### Features
- Isaac Lab extension `goaldex`，可以 editable 安装；注册了 `GoalDex-Teacher-Allegro-v0` 和 `-Play-v0` 两个任务。
- 多物体特权教师环境：Allegro-Biotac 手，5 个 ViserDex 物体（每个 env 分配一个，并标记 one-hot 类别）。
- 观测按 [G] Table 8 实现，共 207 维。
- 奖励、终止条件、基于表现的课程按 [V] 实现。
- 域随机化按 [V] Table XI 实现，物体尺度改用 [G] 的每轴 U(0.5, 1.5)。
- 动作经过 EMA 平滑，并对每个 env 随机化 α 和延迟。
- 教师 actor-critic 按 [G] Table 9（goal 编码器、state 编码器、1024×4 MLP），接入 rsl_rl 3.0.1 的 PPO。
- 训练脚本、评估脚本（[G] §4 协议）、环境自检工具、USD 检查工具。

### Design Rationale
- **不安装 ViserDex 包**：它的 `setup.py` 固定了 `numpy==1.26.4` 和 `gsplat==1.5.3`，装进来会改动现有环境。教师阶段也用不到它，所以只把它的资产配置（Allegro 执行器参数、相机标定）抄过来并注明来源。学生阶段再以 `--no-deps` 的方式引入它的 3DGS 渲染器。
- **自己实现 DR 事件**：Isaac Lab 自带的尺度、冲击力、重力随机化不会保存采样值，而 GoalDex 需要把这些值作为特权观测和学生的重建目标。所以单独实现了会"记录采样值"的版本。
- **目标在 SO(3) 上均匀采样**：Isaac Lab 默认的 in-hand 命令只是绕 x、y 轴各转一次，不是均匀分布，因此重写了命令项。
- **多物体类别用 USD 自定义属性标记**：按 prim 路径顺序反推类别不够可靠，所以在生成时把类别写进 USD 属性，再读回来。

### Notes & Caveats
- 物体 USD 里写死了实测质量，PhysX 中质量优先于密度，所以 [R] 的 `density=500` 不起作用，我们也不再设置它。结果是质量**不随**尺度变化，只受 `object_mass` 的 DR 影响（ASSUMPTION）。
- Isaac Lab 不支持对 articulation 逐 env 缩放，所以 robot scale 恒为 1，观测里填常量。
- 重力是 PhysX 场景级参数，所有 env 共用同一个扰动值。
- 本机是 RTX 3070 8 GB，最多只能跑 4096 envs（峰值显存约 6.9 GB，约 8.6k steps/s）。论文用 24576 envs，所以本机结果**不能**和论文数值直接比较。
- 用 `huggingface_hub` 下载数据经代理会失败，要用 curl 逐个文件下载。另外 zsh 的 `path` 变量和 `$PATH` 是绑定的，写脚本时不要用它当变量名。
