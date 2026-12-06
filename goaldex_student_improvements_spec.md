# GoalDex 学生训练改进：代码修改说明

> 读者：在 `/home/momo/Goaldex` 仓库里改代码的 coding agent。
> 来源：2026-12-03/04 的论文精读讨论与组会汇报（`/home/momo/Papereading/GoalDex_ETH_zurich_reader/goaldex_groupmeeting_20261203/`）。
> 文中的 `S0xx` / `T0xx` 是论文段落和表格的锚点：GoalDex 见 `/home/momo/Papereading/GoalDex_ETH_zurich_reader/paper.md`，SuperMimic 见 `/home/momo/Papereading/Supermimic_bilingual/paper.md`（标作 "SuperMimic S0xx"）。
> **这里的每一项都是假设，还没有被验证。** 它们是我们自己提出的改动，不来自论文。

---

## 0. 总则（先读）

### 0.1 改动分四部分，按顺序做

| 部分 | 内容 | 风险 | 现在能做吗 |
|---|---|---|---|
| **A** | `online_dagger.py` 里的三处低风险改动：按物体分层的 mini-batch、按每物体样本量衰减 β、z_goal 缓存 | 低 | 能。代码和单元测试现在就能做；效果对比要等教师收敛 |
| **B** | 学生训练的耗时剖析（profiling），也就是验证关卡 ① | 低 | 能。计时和教师好坏无关，现有任何教师 checkpoint 都能用 |
| **C** | GoalDex × SuperMimic 融合：学到的世界模型 + 想象 rollout 微调学生 | 高 | 不能。前提是关卡 ① 通过，并且已有一个原样训练好的学生（阶段一） |
| **D** | 验证关卡 ②–④ | — | 跟着 C 走 |

**任何一个关卡不通过就停下，如实向用户报告，不要绕过去继续。**

### 0.2 硬性约束

1. **默认行为不变。** 所有新功能都要有 config 开关，默认值等于现在的行为。论文复现配置（`GoalDexStudentDAggerCfg` 的默认值）跑出来的结果必须和改动前一致。
2. **不动教师。** 教师继续用 PPO；`teacher_env_cfg.py` 和 `train_teacher.py` 都不在这次的改动范围里。
3. **部署时学生的输入和网络结构不变。** 输入仍然是 `o_t = (I_t, I_g, p_t)`：当前 RGB、目标图和 81 维本体感觉（关节位置 16 + 动作历史 64 + 剩余时间 1）。
4. **学生网络绝不接触特权状态。** 仿真状态 S 只能用于 o^wm / f^wm 的输入、奖励、critic 和监督目标，不能写进 `x_t`、`h_t` 或 `b_t`。具体见 §C.13 的禁止清单。
5. **标注来源。** 新代码中凡是论文没有的内容，都在注释里标 `[OURS]`，不确定的取值再加 `ASSUMPTION`，和 `docs/REPRO_SPEC.md` 的 `[G]/[V]/[R]/ASSUMPTION` 约定保持一致。在 `docs/REPRO_SPEC.md` 末尾新增一节，列出这些偏离论文的地方。
6. **CHANGELOG。** 按仓库惯例（中文，`## [版本] - 日期`，分 Features / Design Rationale / Notes & Caveats）写版本条目。建议 A+B 记为 0.4.0，C 记为 0.5.0。
7. **不删除 `logs/` 下的 checkpoint 和评估结果。**

### 0.3 当前仓库状态，会影响实验能不能做

- 按 CHANGELOG 0.3.2，本地教师的评估 CS 在 1.35–4.56 之间，论文是 122.96。0.3.3–0.3.5 修了奖励和 DR 的 bug，之后要重新训练教师。**教师收敛之前，A 只能做功能和等价性测试，不能做效果对比；C 完全不能开始。**
- 仓库只有 5 个物体（ViserDexSplats）。A1/A2 主要针对的是论文 4.4 节的 25 物体场景（T004），这个场景现在复现不了。替代办法见 §A.4。

---

## 1. 背景：为什么要改

### 1.1 论文 4.4 节

- 物体从 5 个增加到 25 个时（T004），教师的 CS 只从 122.96 降到 110.84，学生却从 77.30 掉到 10.11。
- 环境数从 640 加到 1280（4 张 GPU）后，学生恢复到 41.42。
- 作者的解释是物体越多，每个物体分到的样本越少，梯度噪声越大（S032）。从 77.3 到 41.4 的这一步，每个物体的样本少了约 2.5 倍（S042）。

我们算了每个物体每轮迭代得到的样本数，即 `N_env × 45 / N_obj`（T011：每个 env 每轮 45 步）：

| 配置 | 每物体每轮样本 | 学生 CS |
|---|---|---|
| 5 物体，640 env | 5,760 | 77.30 |
| 25 物体，640 env | 1,152 | 10.11 |
| 25 物体，1280 env | 2,304 | 41.42 |

5,760 / 2,304 = 2.5，和作者的说法吻合。

### 1.2 在复现代码里找到的两个机制（未验证）

**(a) mini-batch 覆盖的物体不全。**

`StudentDAggerRunner.update()` 每个 epoch 用 `torch.randperm(N).split(mb)` 把 env 序列打乱，切成 32 份。env 到物体的映射是 `index % N_obj`（`spawners.py`）。

- 640 env 时，每个 mini-batch 有 20 条序列：
  - 25 物体：期望只覆盖 25·(1−(24/25)^20) ≈ **13.9** 个物体。
  - 5 物体：期望覆盖 ≈ 4.94 个，基本都在。但每个物体的条数服从超几何分布，均值 4、标准差约 1.76，各物体的权重在不同 batch 之间波动很大。
- 1280 env、25 物体时，期望覆盖约 20.1 个。

**(b) β 交接太早。**

`beta_init = 0.9`，每轮乘以 `beta_decay = 0.995`。论文没写 β 的衰减单位，`student_cfg.py` 假设按迭代算。按这个假设，β 在第 439 轮降到 0.1 以下。此时每个物体累计的样本数是：

| 配置 | 第 439 轮时每物体累计样本 |
|---|---|
| 5 物体，640 env | 约 253 万 |
| 25 物体，640 env | 约 51 万 |
| 25 物体，1280 env | 约 101 万 |

也就是说，物体多的时候，学生在每个物体上见过的教师示范少得多，就被要求接管控制。

### 1.3 训练成本

学生训练一个策略大约要 2×H100、30 小时（S056）。每一步都要做 3DGS 渲染和两个 ResNet-34 的前向/反向。但这几部分各自占多少时间，目前没有测过，所以有了 B。

---

## Part A：`online_dagger.py` 的三处低风险改动

需要改的文件：

- `source/goaldex/goaldex/learning/online_dagger.py`
- `source/goaldex/goaldex/learning/student_policy.py`
- `source/goaldex/goaldex/tasks/inhand/agents/student_cfg.py`
- `scripts/train_student.py`：加 CLI 参数

新增的配置项都放在 `GoalDexStudentDAggerCfg` 里：

```python
# [OURS] student-training improvements; defaults reproduce the paper setup exactly
minibatch_sampling: str = "random"          # "random" (current) | "stratified_object"
beta_schedule: str = "iteration"            # "iteration" (current) | "per_object_samples"
beta_ref_samples_per_object: float = 5760.0 # 640 envs * 45 steps / 5 objects (paper config)
cache_goal_embedding: bool = False          # encode I_g once per goal instead of every step
```

`train_student.py` 加对应的参数 `--minibatch_sampling`、`--beta_schedule` 和 `--cache_goal_embedding`。

### A.1 按物体分层的 mini-batch（`minibatch_sampling="stratified_object"`）

**现状**：`update()` 第 186 行 `for idx in torch.randperm(N, device=self.device).split(mb):`

**改法：系统抽样。**

1. 取每个 env 的物体类别 `class_ids = get_object_class_ids(self.env)`，从 `goaldex.tasks.inhand.mdp.events` 导入，在 `__init__` 里取一次。多卡时每个 rank 只用自己的本地 env。
2. 每个 epoch：
   - 在每个类别内部随机打乱；
   - 把各类别按随机顺序首尾相接，得到长度为 N 的列表 L；
   - 第 b 个 mini-batch 取 `L[b::n_mb]`。
3. `n_mb` 要等于原实现的 batch 数，即 `ceil(N / mb)`，其中 `mb = max(N // num_mini_batches, 1)`。这样每个 epoch 的优化步数不变。

```python
def stratified_minibatches(class_ids: torch.Tensor, n_mb: int, generator=None) -> list[torch.Tensor]:
    """[OURS] Systematic sampling over a class-grouped random permutation.
    Every env appears exactly once per epoch; each mini-batch holds floor/ceil(n_c / n_mb) envs of class c,
    and when n_c < n_mb no class appears twice in a batch (maximal object coverage)."""
    dev = class_ids.device
    classes = torch.unique(class_ids)
    classes = classes[torch.randperm(len(classes), device=dev, generator=generator)]
    groups = []
    for c in classes:
        ids = (class_ids == c).nonzero(as_tuple=False).squeeze(-1)
        groups.append(ids[torch.randperm(len(ids), device=dev, generator=generator)])
    L = torch.cat(groups)
    return [L[b::n_mb] for b in range(n_mb)]
```

原理：每个类别在 L 里占一段连续区间，步长为 `n_mb` 的抽样会均匀地落在每一段上。

- 640 env、5 物体：每个 batch 正好每个物体 4 条。
- 640 env、25 物体：每个 batch 覆盖 20 个不同物体（20 条序列时的上限），随机抽样只有约 13.9 个。

**要求**

- `"random"` 模式必须原样保留 `torch.randperm(N, device=self.device).split(mb)` 这一次调用，保证随机数流和改动前一致。
- 把采样函数放进一个不依赖 isaaclab 的纯 torch 模块，例如 `learning/dagger_sampling.py`，方便单元测试。

**新增日志**，每轮迭代记录一次：

- `DAgger/objects_per_minibatch`：各 batch 中不同物体数的均值；
- `DAgger/minibatch_class_count_std`：各 batch 内各物体条数的标准差，取均值。

**单元测试**：用合成的 `class_ids = arange(N) % K`。

- N=640，n_mb=32，K=5：每个 batch 每类正好 4 条。
- K=25：每个 batch 有 20 个不同类别。
- 每个 env 每个 epoch 正好出现一次。
- N 不能被 num_mini_batches 整除时，batch 数也要和原实现一致。例如 N=10、num_mini_batches=3：mb = 3，原实现切出 4 个 batch（3/3/3/1），分层模式也应该是 4 个。
- `"random"` 模式在同一个 seed 下给出的索引序列和改动前完全相同。

### A.2 按每物体累计样本衰减 β（`beta_schedule="per_object_samples"`）

**现状**：`learn()` 末尾 `self.beta *= self.cfg.beta_decay`，然后做 cutoff。

**改法**：把每轮的衰减指数换成"这一轮每个物体新增的样本数 / 参考值"。

```python
# [OURS] beta decays per S_ref = beta_ref_samples_per_object samples of the *least-sampled* object.
# Paper config (640 envs, 5 objects, 45 steps): delta = 5760 = S_ref -> identical to the per-iteration schedule.
delta = self.min_envs_per_object_global * self.cfg.num_steps_per_env
self.beta *= self.cfg.beta_decay ** (delta / self.cfg.beta_ref_samples_per_object)
if self.beta < self.cfg.beta_cutoff:
    self.beta = 0.0
```

- `min_envs_per_object_global` 在 `__init__` 里算一次：先数本 rank 每个类别的 env 数；多卡时用 `all_reduce(SUM)` 汇总，再取各类别的最小值。用最小值是因为 N % N_obj ≠ 0 时各物体的 env 数不一样，要按样本最少的那个物体来算（ASSUMPTION）。
- 采用乘法更新，β 本身已经存进 checkpoint，所以续训不需要新增状态，旧 checkpoint 也能直接用。
- 另外记录累计量 `DAgger/samples_per_object`（这一项需要存进 checkpoint；旧 checkpoint 读不到时，用 `iter × delta` 估算）。

**这样改的效果**

| 配置 | 每轮衰减指数 | β 降到 0.1 以下的迭代数 |
|---|---|---|
| 5 物体，640 env | 1 | 第 439 轮，和现在一样 |
| 25 物体，640 env | 0.2 | 约第 2,192 轮 |
| 25 物体，1280 env | 0.4 | 约第 1,096 轮 |

**注意本机的小规模运行。**

- 以 16 env、5 物体为例：每类的 env 数是 4/3/3/3/3，最小值 3，`delta = 135`，每轮的指数约 0.023，β 要到第 18,700 轮左右才降到 0.1 以下。
- 按默认的 `max_iterations = 5000`，训练结束时 β 仍有约 0.50。
- 所以启动时要估算 β 降到 0.1 所需的迭代数，大于 `max_iterations` 就打印 WARNING。冒烟测试继续用 `"iteration"` 模式。

**单元测试**

- 论文配置下，两种模式 1000 轮内的 β 序列逐项一致（相对误差 < 1e-9）。
- 25 物体合成配置下，每轮的指数等于 0.2。
- 保存后加载再续训，β 曲线连续。

### A.3 z_goal 缓存（`cache_goal_embedding=True`）

**现状**

- `splat_images`（`mdp/student_observations.py`）每个目标只渲染一次 I_g，只有换目标或 reset 时才重新渲染。
- 但 `GoalDexStudentPolicy.encode()` 在两处都会把 I_g 重新过一遍 `enc_goal`（ResNet-34，f_φ）和 `proj_goal`：
  - `collect()` 的每一步、每个 env 都编码一次；
  - `update()` 的 `forward_sequence` 每个 mini-batch 要编码 T×mb 张目标图（论文配置下是 45×20 = 900 张），其中真正不同的只有几张。

**改法 1：update 时只编码不同的帧，再 gather 回去。**

梯度经过 gather 时，会在重复的位置上自动求和，所以数学上和原来完全等价。

```python
def unique_goal_index(goal_imgs: torch.Tensor):
    """[OURS] goal_imgs (T, B, 3, H, W) uint8 -> (uniq_flat (K,), gather (T*B,)) such that
    emb_all = emb_unique[gather] with emb_unique = f(goal_imgs.flatten(0, 1)[uniq_flat])."""
    T, B = goal_imgs.shape[:2]
    dev = goal_imgs.device
    new = torch.ones(T, B, dtype=torch.bool, device=dev)
    new[1:] = (goal_imgs[1:] != goal_imgs[:-1]).flatten(2).any(-1)
    t_idx = torch.arange(T, device=dev).view(T, 1).expand(T, B)
    last_new_t = torch.cummax(torch.where(new, t_idx, torch.zeros_like(t_idx)), dim=0).values
    src_flat = (last_new_t * B + torch.arange(B, device=dev).view(1, B)).flatten()
    uniq_flat = new.flatten().nonzero(as_tuple=False).squeeze(-1)
    pos = torch.full((T * B,), -1, dtype=torch.long, device=dev)
    pos[uniq_flat] = torch.arange(len(uniq_flat), device=dev)
    return uniq_flat, pos[src_flat]
```

`encode()` 拆出 `encode_goal()`。`forward_sequence` 在开关打开时只对 `uniq_flat` 处的帧计算 `f_goal = enc_goal(·)` 和 `z_goal = proj_goal(f_goal)`，再用 `gather` 展开回 T×B。`contrastive_on="backbone"` 时，`c_goal` 用的是 `f_goal`，所以 `f_goal` 和 `z_goal` 都要 gather。

**改法 2：collect 时按 env 缓存。**

- 在 runner 里存三个张量：`_goal_img_prev`（N,3,H,W，uint8）、`_f_goal_cache` 和 `_z_goal_cache`。
- 每一步只对满足 `changed = dirty | (img[:,1] != _goal_img_prev).flatten(1).any(-1)` 的 env 重新编码。
- **每次 `collect()` 开始时，把所有 env 都标成 dirty。** 上一轮 `update()` 已经改了权重，旧缓存会过期。
- 给 `forward_step` 增加可选参数 `goal_emb=None`，保持向后兼容。

**前提条件**

- 等价性要求 f_φ 是只依赖输入图像的确定性函数：`freeze_bn=True`（BN 在 eval 模式），并且 MLP 没有 dropout。
- 开关打开时，如果 `freeze_bn=False` 就直接 `raise`。否则 BN 用的是 batch 统计量，去重会改变结果。
- 如果两个目标碰巧渲染出完全相同的图像（例如对称的物体），复用嵌入同样是精确的，因为嵌入只是图像的函数。

**单元测试**，不需要仿真，直接构造 `GoalDexStudentPolicy`，用 fp32、关 amp：

- 用一个 T=45、B=8、每条序列里换 0–3 次目标的随机 batch，比较开关前后 `forward_sequence` 的所有输出和全部参数梯度：rtol 1e-4，atol 1e-5。
- `collect` 式的逐步调用连续跑 10 步，动作完全一致。
- 报告 update 和 collect 各自省下的时间（用 B 的计时工具）。

`eval_student.py` 可以选择接入这个缓存，默认不开。

### A.4 Part A 的实验验收（要等教师收敛）

**对照组**：baseline，加上 A1、A2、A1+A2 三个组合，每组 3 个 seed。A3 只影响速度，不进入效果对比，只需要通过等价性测试。

**评估**：用 `scripts/eval_student.py`（[G] §4 协议，3 个 seed），报告：

- CS 的均值 ± 标准差；
- `per_object_cs`；
- TTS 和成功预测 F1。

**判定规则**：只有差异大于 seed 之间的标准差，才算有效。否则如实报告"无效果"，不要挑 seed。

**25 物体场景复现不了，用两个代理实验：**

1. **样本稀缺代理**：5 物体、128 env。此时每物体每轮样本 = 128×45/5 = 1,152，和"25 物体、640 env"相同。但每个 batch 只有 4 条序列（128/32），覆盖情况和 25 物体并不一样，报告时要写明这一点。
2. **纯机制验证**：只做 A.1/A.2 里的合成单元测试。

---

## Part B：耗时剖析（验证关卡 ①）

**目的**：在投入 Part C 之前，先确定 3DGS 渲染和 ResNet 在一次迭代里占多大比例。想象 rollout 省掉的正是这两部分（物体渲染和 `enc_obj`）。物理仿真会换成 f^wm，GRU、heads 和优化器的开销照旧。所以单样本加速的上限大约是 1/(1−r)。

### B.1 实现

- 新增 `scripts/tools/profile_student.py`。也可以在 `train_student.py` 里加 `--profile_iters K`，二选一，推荐独立工具。它复用 `StudentDAggerRunner`，用任意一个教师 checkpoint 即可，因为计时和教师好坏无关。
- 新增 `source/goaldex/goaldex/utils/profiling.py`：一个具名的计时上下文管理器，`enabled=False` 时什么都不做。
- **计时方式**：profiling 模式下，每个区段的前后都调用 `torch.cuda.synchronize()`，再用 `time.perf_counter()` 计时。不能只用 torch 的 CUDA events，因为 PhysX 在自己的 CUDA stream 上跑，events 统计不到。同时报告不开 profiling 时的 `Perf/steps_per_s`，用来说明计时本身带来的开销。

**计时区段**（括号里是代码位置）：

| 区段 | 位置 |
|---|---|
| `env.step` 总时间 | `collect()` |
| 物体渲染：`renderer.render`、`masker.apply`、`binary_opening`、`augment_images` 分别计时 | `splat_images.render_current` |
| 目标渲染 | `splat_images.render_goal` |
| 物理及其他 ≈ `env.step` − 整个 `splat_images.__call__` | 推导得到 |
| 学生前向，分 `enc_obj`、`enc_goal`、其余（proj + prop + GRU + heads） | `forward_step` |
| 教师前向 | `teacher_action` |
| update 前向，分 `enc_obj`、`enc_goal`、GRU 循环、heads | `forward_sequence` |
| update 反向（整体）、`optimizer.step`、多卡时的 all-reduce | `update()` |

**反向传播的拆分**：在真实循环里只能测到反向的总时间。另外做一个 micro-benchmark，用和实际完全相同的形状：

- ResNet-34 + VisMLP 的前向+反向，输入是 `(T·mb, 3, 120, 120)` 的 uint8；
- GRU 的前向+反向，输入是 `(T, mb, 1536)`。

amp 和 `grad_checkpoint` 的设置也要和实际一致。用这两个结果按比例拆分真实的反向时间。

**可选**：加 `--torch_profiler`，对 2 轮迭代导出 chrome trace。

**流程和输出**

- 先预热 3 轮，再统计至少 10 轮。
- 结果写到 `outputs/profile_student/<timestamp>/profile.json` 和 `profile.md`。
- 报告里记录环境信息：GPU 型号、`num_envs`、`num_mini_batches`、`amp`、`grad_checkpoint`、`render_batch_size`、`masking_storage_device`。
- 至少跑两个配置：本机能放下的最大规模，以及服务器上的论文规模（2 GPU × 320 env）。

### B.2 停止规则

- r = （渲染 + 两个 ResNet 在 collect 和 update 中的前向/反向）/ 每轮迭代总时间。
- 再单独报告 r_obj = （物体渲染 + `enc_obj` 的前向/反向）/ 总时间。开了 A3 以后，目标编码基本不再花时间，想象能省的只剩这一部分。

| 结果 | 结论 |
|---|---|
| r < 0.5 | 想象省不了多少。**停止 Part C**，向用户报告各部分的占比 |
| r ≥ 0.5 | 报告 r 和 r_obj，然后等阶段一的学生就绪，再进入关卡 ② |

---

## Part C：GoalDex × SuperMimic 融合（关卡 ① 通过、并有阶段一学生之后才开始）

### C.0 一句话设计

**只替换世界，不替换学生。**

- 真实 rollout：仿真器推进状态 s，渲染出 I_t，再由 f_θ 得到 z_obj。
- 想象 rollout：学到的 f^wm 推进状态 ŝ，o^wm 直接从 ŝ 给出 ẑ_obj，不渲染。
- 两种模式共用同一套学生参数，包括 GRU（f_rnn）和 π。部署时只运行原来的学生。

```
真实:  s_t --sim--> s_{t+1}         s_t --3DGS--> I_t --f_θ--> z_obj ┐
想象:  ŝ_t --f^wm--> ŝ_{t+1}        ŝ_t --o^wm-----------------> ẑ_obj ┤
                                                                    ├─> x_t=[z_obj, z_goal, z_prop] --GRU--> h_t --> b_t --π--> a_t
                                   z_goal = f_φ(I_g)（每个目标算一次） ┤
                                   z_prop = PropMLP(norm(p_t 或 p̂_t)) ┘
循环: S → X → H → A → S；奖励 r(s,a,g) 和 critic V(s,g,ξ) 都在 S 上计算
```

**为什么注入层选 X（GRU 的输入），而不是 O（图像）或 H（信念）**：o^wm 的输出要满足三条标准。

- (a) 由 s 唯一决定，加上可以建模的噪声；
- (b) 信息量不超过观测 o；
- (c) 计算便宜。

z_obj 三条都满足。

### C.1 新增文件

```
source/goaldex/goaldex/learning/world_model.py     # ObsWorldModel (o^wm), DynamicsWorldModel (f^wm), StateCritic (V)
source/goaldex/goaldex/learning/imagination.py     # 状态打包、动作处理复刻、imagined_reward、软终止、ImaginationRollout
source/goaldex/goaldex/learning/wm_dataset.py      # 真实轨迹记录与回放缓冲区
source/goaldex/goaldex/tasks/inhand/agents/world_model_cfg.py
scripts/collect_wm_data.py                         # 用冻结的阶段一学生（+β 混合/教师）采集轨迹
scripts/train_world_model.py                       # 阶段二：拟合 o^wm 和 f^wm
scripts/eval_world_model.py                        # 关卡 ②
scripts/finetune_student_imagination.py            # 阶段三
scripts/eval_student.py                            # 加 --zobj_source（关卡 ③）
```

### C.2 状态 S、环境参数 ξ 和目标 g 的定义

**动态状态 s_t**，用原始物理量，不做归一化（归一化器在数据集上单独拟合，之后固定不变）：

| 量 | 维数 | 来源 |
|---|---|---|
| 关节位置 q（rad） | 16 | robot data |
| 关节速度 q̇ | 16 | `joint_vel` |
| 物体位置（env 坐标系） | 3 | `object_pos_e` |
| 物体四元数（w ≥ 0 规范化） | 4 | `object_quat` |
| 物体线速度和角速度 | 6 | `object_velocities` |
| 动作处理的内部状态：延迟队列 + EMA 后的动作 | (cap+1)×16 + 16 | `RandomizedEMAJointPositionAction` 的 `_queue`、`delay_steps` 和 EMA 状态 |
| 自上次成功以来的时间（用来倒数剩余时间） | 1 | `GoalOrientationCommand.metrics["time_since_success"]` |

**回合内不变的参数 ξ**：

- 物体类别 one-hot（5）、`object_scale`（3）、`object_mass`（1）、`robot_scale`（3）、`actuator_gains`（32）、`gravity`（3）、`ema_alpha`（1）、`action_delay`（1）；
- 摩擦等其他 DR 参数，如果能读到就一并加入。

**目标 g**：目标四元数（4）。目标位置是常数。

**不放进 s 的量**：

- 随机外力冲击：在 f^wm 里当作预测噪声处理（ASSUMPTION）。
- 接触力：只作为 f^wm 的可选辅助输出，不作为输入。

### C.3 动作处理：直接复刻，不要学

`RandomizedEMAJointPositionAction.process_actions`（`mdp/actions.py`）里的延迟队列、EMA 和映射到关节限位，都是已知的确定性代码。

- 在 `imagination.py` 里用纯 torch 写一个可微的复刻版本，让 f^wm 的输入是实际下发的关节目标 q_target，而不是原始动作。
- **验收**：在记录下来的真实数据上，复刻版本的输出和 env 里的值逐位一致，或误差在 1e-6 以内。

### C.4 o^wm：从状态 s 预测 ẑ_obj

**输入**：

- 物体在相机坐标系下的位姿（相机外参用 `VISERDEX_CAMERA_ROT_ROS` 和相应的平移）；
- 物体类别 one-hot 和 `object_scale`；
- 关节位置 q（手指遮挡取决于它）。

**输出**：512 维的均值 μ 和对数方差 log σ²（对角）。

**监督目标**：冻结的阶段一学生给出的 `z_obj = proj_obj(enc_obj(I_t))`，也就是拼进 x_t 的那个 512 维向量。

**训练**：

- 损失用高斯 NLL（建议 β-NLL）。另外报告 MSE 和余弦相似度。
- 采数据时开着和训练相同的增强（splat 增强、图像增强、手部遮挡），让方差去吸收渲染的随机性。

**在想象中使用**：

- **噪声**：`ẑ = μ + σ ⊙ ε`，ε 不传梯度。备选方案：从训练残差里重采样。
- **视觉延迟**：对 ẑ_obj 做零阶保持，参数和 env 一样（`hold_prob = 0.3`，`hold_max = 2`）。

**网络**：MLP [1024, 1024, 512]，ELU（ASSUMPTION）。阶段三里 o^wm 的权重冻结，但梯度要能穿过它传到输入 ŝ，否则 S→X→H→A→S 这条 BPTT 链路就断了。

### C.5 f^wm：状态转移模型

**接口**：`(s_t, q_target_t, ξ) → s_{t+1}`。

- 预测增量：位置和速度直接加；旋转先预测轴角或 6D 增量，再用四元数乘法作用到当前姿态上。
- 动作处理的状态不由网络预测，由 C.3 的复刻代码直接推进。

**训练**（SuperMimic S020）：

- 在真实轨迹上做 **k = 8 步自回归 rollout** 的损失：各量归一化后的 MSE，加上四元数的测地角损失；
- 不要跨越 `dones` 的回合边界。
- 可选：用 3–5 个成员的 ensemble，用成员之间的分歧监测模型被策略钻空子的情况。

**数据**：

- 冻结的阶段一学生的 rollout，再混入一部分教师 rollout 扩大覆盖面；
- DR 保持开启；
- 和 o^wm 的数据一起采集。

### C.6 构造想象中的本体感觉 p̂_t

p̂_t 的维数和拼接顺序必须和 `PropCfg` 完全一致。用 `env.observation_manager.active_terms["policy"]` 核对顺序。

| 分量 | 维数 | 构造方式 |
|---|---|---|
| `joint_pos_limit_normalized` | 16 | 由 ŝ 中的 q 按关节限位归一化，加 std = 0.005 的高斯噪声（和 env 一样） |
| `last_action` × 4 | 64 | 学生自己前 4 步输出的原始动作（和 env 的 `raw_actions` 一样，是未经延迟的策略输出） |
| `remaining_time` | 1 | `success_window_s − time_since_success`，每步减 dt（1/30 s）；硬成功时重置 |

z_prop 由原来的 `prop_enc(prop_norm(p̂_t))` 计算。**想象数据不能调用 `prop_norm.update()`**，归一化统计量在阶段三期间全程冻结。

### C.7 想象 rollout 主循环

```python
# 阶段三，一次想象 update（B 条起点，H 步）
s, xi, g, cache = replay.sample(B)            # 真实起点：s_0, ξ, 目标四元数 g，以及 s_0 之前 W 步缓存的 x（z_obj, z_goal, z_prop）
with torch.no_grad():
    h = warmup_gru(policy, cache.x, cache.dones)  # 用"当前"GRU 跑一遍缓存的真实 x，得到 h_0（W = 45，ASSUMPTION）
z_goal = cache.z_goal_last                    # 编码器冻结，直接复用
c = torch.ones(B); J = 0.0
for t in range(H):                            # H = 32（要先过关卡 ②）
    mu, logvar = owm(s, xi)
    z_obj = zoh(mu + (0.5 * logvar).exp() * torch.randn_like(mu))   # 噪声 + 视觉延迟
    p_hat = build_prop(s, act_hist, time_left)
    x = torch.cat([z_obj, z_goal, policy.prop_enc(policy.prop_norm(p_hat))], -1)
    o, h = policy._rnn(x.unsqueeze(0), h)
    b = policy.latent_enc(o.squeeze(0)) + policy.feature_enc(x)
    a = policy.actor(b)                       # 用均值；如需探索，用重参数化采样
    q_tgt, act_state = process_actions(a, act_state, xi)   # C.3
    s_next = fwm(s, q_tgt, xi)
    r = imagined_reward(s, a, s_next, g, xi)  # C.8
    d = soft_drop(s_next)                     # C.8
    p_succ = soft_success(s_next, g)          # C.9
    J = J + gamma**t * c * (r + gamma * p_succ * V_newgoal(s_next, xi))
    c = c * (1 - d) * (1 - p_succ)            # 软存活：c_{t+1} = c_t (1 - d̂_{t+1})（SuperMimic S016），再乘以"没在这一步达成目标"
    s, act_hist, time_left = s_next, push(act_hist, a), time_left - dt
J = J + gamma**H * c * V(s, g, xi)            # 末端 critic 自举
```

**Ĵ 的完整定义**：Ĵ = Σ_{t=0}^{H−1} γ^t ĉ_t r̂_{t+1} + γ^H ĉ_H V(ŝ_H, g, ξ)，再加上 C.9 的"达成目标后换新目标"分支。

### C.8 在 S 上计算奖励（`imagined_reward`）

逐项复刻 `teacher_env_cfg.py` 的 `RewardsCfg`，权重相同，再像 Isaac Lab 的 `RewardManager` 那样乘以 step_dt：

| 项 | 权重 | 在 S 上的计算 |
|---|---|---|
| `orientation_tracking` | 1.0 | 1 / (d_θ + 0.1)。d_θ 要用数值稳定的测地角（atan2 形式）；`2·acos(|w|)` 在 0 附近梯度是无穷大 |
| `success_bonus` | 250 | **平滑**为 σ((0.1 − d_θ)/τ_s)，τ_s = 0.02 rad（ASSUMPTION）。训练时的成功阈值是 0.1 rad，评估时是 0.4 rad |
| `object_dropped` | −10 | 乘以软终止概率 d̂ = σ((‖p_robot_root − p_obj‖ − 0.3)/τ_d)，τ_d = 0.01 m（ASSUMPTION） |
| `object_distance` | −20 | ‖p_obj − p_goal‖₂ |
| `object_velocity` | −1e-3 | 物体线速度的平方和 |
| `joint_velocity` | −8e-2 | q̇ 的平方和 |
| `action_magnitude` / `action_rate` | −0.80 / −0.12 | 按 `mdp/rewards.py` 里的定义 |
| `joint_work` / `joint_torques` | −0.12 / −50 | τ 用 PD 律从 ξ 中的 `actuator_gains`、q_target、q 和 q̇ 解析计算。如果和 env 的力矩对不上，改由 f^wm 增加一个力矩输出头 |

**验收**：

- 在记录下来的真实转移上，取 τ → 0（硬阈值），复刻函数的每一项都要和 env 的奖励项一致，相对误差 < 1e-4。
- 每项的真实值从 `env.reward_manager._step_reward` 读取。注意它存的是未乘 dt 的值（`value / dt`）。
- 实在对不齐的项，列出来报告。

### C.9 想象中达成目标怎么处理

真实环境里，达成目标后会立即换一个新目标（`update_goal_on_success`），学生也会看到新的目标图。想象中没有新目标的 z_goal，所以把"达成目标"当作一个分支：

- **仍在当前目标上的分支**：权重乘以 (1 − p_succ)，继续想象。
- **已经达成的分支**：拿到成功奖励，后续价值用 `V_newgoal(s, ξ) = mean_k V(s, g'_k, ξ)` 自举。g'_k 从 `commands.py` 的目标分布里采样 K = 4 个（ASSUMPTION）。

如果实现太复杂，可以先用简化版：达成目标的分支只拿奖励，不做自举。报告里要写明用的是哪一种。

### C.10 critic V(s, g, ξ)

- **网络**：MLP。输入是特权量，这没有问题：critic 只在训练中使用，不部署。
- **目标值**：在想象轨迹上计算 TD(λ) 目标（不传梯度），γ = 0.998、λ = 0.95，和教师 PPO 一致，保证奖励尺度相同（ASSUMPTION）。
- **锚定**：再加上真实 rollout 的回报作为锚定。
- **稳定性**：用目标网络或 EMA（SHAC 的做法）。
- **初始化**：也可以用教师的 critic 初始化。但教师 critic 的输入组和这里不同，适配起来成本较高，所以不作为默认做法。

### C.11 起点和 h_0

- **回放缓冲区的内容**：真实的 s_0、ξ、g 和动作处理状态，以及 s_0 之前 W 步的真实 x 序列（z_obj、z_goal、z_prop）和 `dones`。
- **为什么缓存 x 不会过期**：阶段三冻结了编码器、`prop_enc` 和 `prop_norm`，所以 x 不会变。会变的只有 GRU，因此 h_0 每次都要用当前的 GRU 重新跑一遍得到。
- **严禁用 s 直接构造或修改 h**。这就是我们去掉 g′ 的原因，见 C.13。

### C.12 三个阶段的训练

**阶段一：原样训练 GoalDex**（DAgger + 渲染，可以带上 Part A 的改动）。

这一步省不掉。T002 显示冻结的预训练特征 CS ≈ 0，z_obj 必须从交互中学出来。

**阶段二：冻结阶段一学生的编码器**（`enc_obj`、`enc_goal`、`proj_*`、`prop_enc`、`prop_norm`），然后：

- 采集数据（`collect_wm_data.py`）；
- 拟合 o^wm 和 f^wm（`train_world_model.py`）；
- 依次通过关卡 ② 和 ③。

**阶段三：在想象中微调**（`finetune_student_imagination.py`）。

- **可训练**：`rnn`、`latent_enc`、`feature_enc`、`actor`。
- **冻结**：所有编码器、`prop_norm`、o^wm、f^wm（f^wm 和 o^wm 会定期重新拟合，见下文）。
- **损失**：

  L = L_BC(real) + λ_recon · (L_recon + L_q)(real) + λ_J · (−Ĵ / σ_J)

  - 去掉 L_cont：它只作用在已经冻结的编码器上，不会产生梯度。
  - 保留重建损失：防止信念 b 坍缩（S016），它只在真实数据上计算。
  - σ_J 是 Ĵ 的滑动标准差；λ_J 从 0.01 开始扫（ASSUMPTION）。
- **交替进行**：
  - 每做 K_real 次想象 update，就跑一次真实的 `collect()`（β = 0，学生执行动作，教师给标签）。这一步提供 L_BC 的数据、刷新回放缓冲区，并给出真实 CS。
  - 每 M 轮用新数据重新拟合 o^wm 和 f^wm（Dreamer 式交替，因为学生的状态分布会漂移；K_real 和 M 是 ASSUMPTION）。
- **梯度处理**：
  - 全局梯度范数裁剪到 1.0；
  - 记录想象 horizon 上每一步的梯度范数；
  - 加一个开关，可以对 survival 权重 c 里的 d̂ 和 p_succ 做 stop-grad；
  - 梯度爆炸时先把 H 减半。
- **监测模型被钻空子**：持续记录想象回报 Ĵ 和真实回报的差距，以及 ensemble 分歧。差距持续扩大时，停下来重新拟合，并报告给用户。

**已知风险**（汇报里讲过）：

- 手和物体的接触很难建模（SuperMimic 不涉及物体交互）；
- 梯度穿过接触切换时可能爆炸；
- 策略可能利用 o^wm 的误差；
- 一阶梯度容易陷入局部最优，这也是教师仍然用 PPO 的原因。

### C.13 禁止清单

1. **不要实现 g′（S→H）。** 不要用 s 去初始化、覆盖或校正 h_t 和 b_t。s 里有精确的质量、摩擦等信息，而 GoalDex 从 h 重建质量的误差有 24.7%（T001）。在 g′ 上训练出来的策略，等于换了个形式的特权教师。
2. **不要实现 F^wm（在 H 层的世界模型）。** 信念更新需要新的观测，H 行上的箭头只是 GRU 自身的记忆。世界只有一个，就是 S 层的 f^wm，它有仿真真值作为监督。
3. **重建头 g（`recon` / `completion`）只作为辅助损失。** 不要把它的输出放回想象环路里当状态用。
4. 部署时学生的输入不变，不新增任何特权输入。
5. 教师的训练方式不变（PPO）。

---

## Part D：验证关卡 ②–④（关卡 ① 见 B.2）

**② f^wm 的精度**（`eval_world_model.py`）

- **做法**：用留出的真实轨迹，按物体分组，用记录下来的动作做 8 步和 32 步的开环 rollout。
- **报告**：
  - 朝向测地误差（rad）的中位数和 p90；
  - 物体位置误差（mm）；
  - 关节位置误差；
  - 掉落预测的 AUC。
- **停止规则**：
  - 如果 32 步时朝向误差的中位数和 0.4 rad 是同一个量级，H = 32 就没有意义。
  - 报告 H*，即中位误差 < 0.1 rad 的最大 horizon（阈值是 ASSUMPTION，由组里确定）。
  - **H* < 8 时停止 Part C。**

**③ 替换 o^wm**（`eval_student.py --zobj_source {image, owm_mean, owm_sample}`）

- **做法**：在真实仿真里运行冻结的阶段一学生，只把 z_obj 换成 o^wm(s_t)，s_t 取自仿真真值。
- **报告**：和用图像输入时相比，CS 和 `per_object_cs` 下降了多少；同时报告 ẑ 和 z 的余弦相似度。
- **停止规则**：下降幅度超过组里设定的阈值就停。建议从 20% 起讨论（ASSUMPTION）。这说明 o^wm 没有学到策略真正依赖的信息。

**④ 等墙钟时间比较**

- **做法**：从同一个阶段一 checkpoint 出发，两组各 3 个 seed：
  - A 组继续做 DAgger，跑 T 小时；
  - B 组做阶段二 + 阶段三，总共 T 小时，**阶段二的时间也计入预算**。
- **评估**：用 `eval_student.py`，3 个 seed，报告 CS 的均值 ± 标准差、`per_object_cs`、TTS 和 F1。
- **判定**：提升大于 seed 之间的标准差才算有效。否则作为负结果如实报告。

---

## Part E：待定事项和假设（请在代码注释和报告中保留）

1. β 衰减的单位（按迭代还是按样本），论文没写。现有代码按迭代计，A.2 只是一个备选。
2. A.2 的参考值 `beta_ref_samples_per_object = 5760`，以及"取样本最少的物体"这个规则。
3. 关卡阈值：B.2 的 r < 0.5、② 的 0.1 rad 和 H* ≥ 8、③ 的 20%，都需要组里确认。
4. 想象部分的超参：τ_s、τ_d、K（新目标采样数）、λ_J、H、W、K_real、M，以及 o^wm / f^wm / V 的网络尺寸。
5. 外力冲击不建模，当作噪声处理。
6. 25 物体场景（T004）没有资产，复现不了，只能用 A.4 的代理实验。
7. 教师还没有收敛（CHANGELOG 0.3.2），A 的效果对比和整个 C 都依赖于它。

---

## 交付顺序和每步要回报的内容

| 步骤 | 交付物 | 回报给用户的内容 |
|---|---|---|
| 1 | A1–A3 + 单元测试 + CHANGELOG 0.4.0 + REPRO_SPEC 新增一节 | 改了哪些文件；测试输出；确认默认配置下行为不变；`preflight_paper_scale.sh` 在默认开关下仍然通过 |
| 2 | B 的剖析工具和至少两个配置的剖析结果 | 各区段占比的表格、r 和 r_obj，以及按 B.2 得出的"继续/停止"结论 |
| 3 | 教师收敛后做 A.4 的实验 | 各组 3 个 seed 的结果和是否有效的判定 |
| 4 | 关卡 ① 通过且有阶段一学生之后：C.1–C.6、阶段二、关卡 ②③ | 关卡 ②③ 的数字和继续/停止的结论 |
| 5 | 阶段三和关卡 ④ | 等墙钟时间比较的结果 |

每一步完成后都要停下来等用户确认，再进入下一步。
