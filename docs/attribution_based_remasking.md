# Attribution-based Fragment Remasking for GenMol

## 1. Motivation

### 1.1 现有方法的问题

GenMol 在 goal-directed hit generation 和 lead optimization 中使用 **fragment remasking** 策略探索化学空间。其核心流程为：

1. 将分子编码为 SAFE 字符串（由 `.` 分隔的多个片段）
2. **随机选择**一个片段
3. 将该片段替换为 mask tokens
4. 用 MDLM 重新生成该位置的片段

问题出在第 2 步。当前实现（`sampler.py:199`）：

```python
frag_idx = random.randint(0, len(special_token_idx) - 2)
```

随机选择意味着：
- 高概率选中对目标属性已经有正贡献的"好"片段，白白浪费一次生成机会
- 真正需要替换的"瓶颈"片段可能迟迟不被选中
- 在有限的优化迭代次数内，探索效率低下

### 1.2 改进思路

**核心假设**：分子中不同片段对目标属性的贡献是不均匀的。如果能识别出贡献最差的片段并优先替换，可以显著提升优化效率。

**理论保证**：当所有片段贡献相近时，attribution-based 选择退化为 random，因此下界等于现有方法。任何贡献不均匀的情况都会带来正向提升。

### 1.3 相关工作

| 方法 | 来源 | 思想 |
|------|------|------|
| Leave-one-out attribution | Shapley value 近似 | 通过逐个移除特征计算贡献 |
| Fragment-based drug design | Erlanson et al. | 片段级别的结构-活性关系（SAR） |
| Attention-based attribution | Transformer interpretability | 用 attention 权重估计 token 重要性 |
| Integrated Gradients | Sundararajan et al., 2017 | 沿插值路径积分梯度 |

我们选择 **Leave-One-Out (LOO)** 作为主方案，因为：
- 不需要梯度（兼容黑盒 oracle 如 docking）
- 实现最简单
- 对 SAFE 片段结构天然适配（片段之间由 `.` 分隔，移除操作自然）

---

## 2. 方法设计

### 2.1 Leave-One-Out Fragment Attribution

给定分子 X 的 SAFE 表示包含 N 个片段 `[f_1, f_2, ..., f_N]`：

```
Attribution(f_i) = Score(X) - Score(X \ f_i)
```

- `Score(X)` = 完整分子的目标属性得分
- `Score(X \ f_i)` = 移除片段 f_i 后剩余部分的得分
- 贡献为正 → f_i 对属性有益（保留）
- 贡献为负 → f_i 对属性有害（优先 remask）

**选择策略**：选择 attribution 最低（或等价地，`Score(X \ f_i)` 最高）的片段进行 remask。

### 2.2 Scorer 的选择

根据任务的不同，scorer 可以是：

| 任务 | 推荐 Scorer | 计算开销 |
|------|-------------|----------|
| Lead optimization (QED) | `QED.qed(mol)` | ~1ms |
| Lead optimization (SA) | `sascorer.calculateScore(mol)` | ~1ms |
| Lead optimization (Docking) | Vina docking score | ~30s/mol |
| PMO benchmark | oracle function | 视 oracle 而定 |

**关键设计决策**：对于昂贵的 oracle（如 docking），不在 attribution 阶段调用它。改用廉价代理 scorer（如 QED + SA 组合）做 attribution，仅在最终生成后调用真实 oracle 评估。

### 2.3 处理边界情况

| 情况 | 处理方式 |
|------|----------|
| 分子只有 1 个片段 | 直接 remask 该片段（无需 attribution） |
| 分子有 2 个片段 | 直接比较两者，选得分较低的 |
| 移除片段后无法构成有效分子 | 给该片段赋值 -inf（默认被选中） |
| 所有片段 attribution 相等 | 退化为随机选择 |

### 2.4 Softmax 采样变体

除了贪心地选最差片段，还可以用 softmax 采样引入随机性：

```python
# 负 attribution 作为 logits（越差越可能被选）
logits = -attributions / temperature
probs = softmax(logits)
frag_idx = np.random.choice(N, p=probs)
```

`temperature` 控制探索-利用平衡：
- temperature → 0：贪心选最差（纯利用）
- temperature → ∞：退化为均匀随机（纯探索）

---

## 3. 实现步骤

### 3.1 修改 `src/genmol/sampler.py`

#### Step 1: 添加 fragment attribution 计算函数

```python
def _compute_fragment_attribution(self, encoded_smiles, scorer):
    """计算每个片段的 leave-one-out attribution score。
    返回贡献最差的片段的索引。"""
    frags = encoded_smiles.split('.')
    n_frags = len(frags)
    
    if n_frags <= 1:
        return 0
    
    loo_scores = []
    for i in range(n_frags):
        remaining = '.'.join(frags[:i] + frags[i+1:])
        remaining_smiles = safe_to_smiles(remaining, fix=True)
        if remaining_smiles is None:
            loo_scores.append(-float('inf'))
        else:
            loo_scores.append(scorer(remaining_smiles))
    
    # 去掉哪个片段后总分最高 → 该片段是瓶颈
    return int(np.argmax(loo_scores))
```

#### Step 2: 修改 `remask` 方法

```python
def remask(self, smiles, input_ids=None, scorer=None, attribution_temp=0.0, **kwargs):
    encoded_smiles = sf.SAFEConverter(slicer=self.slicer, ignore_stereo=True).encoder(smiles, allow_empty=True)
    x = input_ids
    if x is None:
        x = self.model.tokenizer([encoded_smiles],
                                  return_tensors='pt',
                                  truncation=True,
                                  max_length=self.model.config.model.max_position_embeddings)['input_ids']
    
    special_token_idx = [0] + (x[0] == self.dot_index).nonzero(as_tuple=True)[0].tolist() + [len(x[0]) - 1]
    n_frags = len(special_token_idx) - 1
    
    # Attribution-based fragment selection
    if scorer is not None and n_frags > 2:
        if attribution_temp == 0:
            # 贪心选择贡献最差的片段
            frag_idx = self._compute_fragment_attribution(encoded_smiles, scorer)
        else:
            # Softmax 采样
            frag_idx = self._compute_fragment_attribution_stochastic(
                encoded_smiles, scorer, attribution_temp)
    else:
        frag_idx = random.randint(0, len(special_token_idx) - 2)
    
    # 后续 mask 替换逻辑不变
    mask_start_idx = special_token_idx[frag_idx] + 1
    mask_end_idx = special_token_idx[frag_idx + 1]
    num_insert_mask = random.randint(5, 15)
    num_insert_mask = min(num_insert_mask,
                          self.model.config.model.max_position_embeddings - x.shape[-1] + mask_end_idx - mask_start_idx)
    x = torch.hstack([x[:, :mask_start_idx],
                      torch.full((1, num_insert_mask), self.model.mask_index),
                      x[:, mask_end_idx:]])
    samples = self.generate(x, **kwargs)
    if samples:
        return samples[0]
    return smiles
```

#### Step 3: 修改 `mask_modification` 传递 scorer

```python
def mask_modification(self, smiles, min_len=30, scorer=None, attribution_temp=0.0, **kwargs):
    encoded_smiles = sf.SAFEConverter(slicer=self.slicer, ignore_stereo=True).encoder(smiles, allow_empty=True)
    x = self.model.tokenizer([encoded_smiles],
                              return_tensors='pt',
                              truncation=True,
                              max_length=self.model.config.model.max_position_embeddings)['input_ids']
    if x.shape[-1] < min_len:
        return self.addmask(smiles, num_edit=min_len-x.shape[-1]+1, **kwargs)
    return self.remask(smiles, input_ids=x, scorer=scorer, attribution_temp=attribution_temp, **kwargs)
```

### 3.2 修改 `scripts/exps/lead/run.py`

```python
def generate(self):
    for _ in range(1000):
        frag1, frag2 = random.sample([frag for prop, frag in self.population], 2)
        smiles = Chem.MolToSmiles(self.attach(frag1, frag2))
        if smiles is None: continue
        
        # 定义 scorer（廉价代理）
        def scorer(s):
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                return -float('inf')
            return QED.qed(mol)  # 或组合 scorer
        
        smiles = self.sampler.mask_modification(
            smiles, min_len=50, gamma=self.args.gamma,
            scorer=scorer, attribution_temp=self.args.attribution_temp)
        if smiles is not None:
            smiles = sorted(smiles.split('.'), key=len)[-1]
        return smiles
```

### 3.3 修改 `scripts/exps/pmo/main/genmol/run.py`

类似修改，在 `generate` 方法中传入 scorer。PMO 场景中 scorer 可以直接用 oracle（因为 PMO 允许的 oracle call 预算通常充足）。

---

## 4. 实验设计

### 4.1 实验一：Lead Optimization

**目标**：验证 attribution-based remasking 提升 lead optimization 成功率和收敛速度。

**设置**：
- 5 个 docking targets: `parp1`, `fa7`, `5ht1b`, `braf`, `jak2`
- 每个 target 3 个起始分子（idx 0, 1, 2）
- 相似性阈值：0.4
- 每组 3 次随机种子

**对比方法**：

| 方法 | 描述 |
|------|------|
| Random (baseline) | 原始 GenMol，随机选择片段 |
| Attribution-QED | 用 QED 作为 scorer 做 attribution |
| Attribution-SA | 用 SA score 作为 scorer |
| Attribution-Combined | QED * SA 组合 scorer |
| Attribution-Stochastic (τ=0.5) | Softmax 采样，temperature=0.5 |
| Attribution-Stochastic (τ=1.0) | Softmax 采样，temperature=1.0 |

**超参数**：其他超参数与原论文一致（num_gen=100, num_iter=10）。

### 4.2 实验二：PMO Benchmark

**目标**：验证在 hit generation 场景下的效果。

**设置**：
- 23 个 PMO oracles（与原论文一致）
- 预算：10000 oracle calls
- 每组 3 次随机种子

**对比方法**：

| 方法 | 描述 |
|------|------|
| Random (baseline) | 原始 GenMol |
| Attribution-Oracle | 直接用 PMO oracle 做 attribution |
| Attribution-QED-proxy | 用 QED 作为代理 scorer |

### 4.3 实验三：消融实验

**目标**：理解各设计选择的影响。

| 消融项 | 变量 |
|--------|------|
| Scorer 选择 | QED / SA / QED*SA / Docking(proxy) |
| Temperature | 0, 0.25, 0.5, 1.0, 2.0 |
| 片段数量阈值 | n_frags > 1 / > 2 / > 3 时启用 attribution |
| Attribution 频率 | 每次都做 / 50% 概率做 / 仅前 K 轮做 |

### 4.4 实验四：计算效率分析

**目标**：证明 attribution 的额外计算开销可忽略。

**测量**：
- 每次 attribution 计算的平均耗时
- 对比：一次 MDLM generate 的耗时
- 总体 wall-clock time 的增加比例

---

## 5. 评估指标

### 5.1 Lead Optimization 指标

| 指标 | 定义 | 意义 |
|------|------|------|
| Success Rate (%) | 满足所有约束的任务占比 | 主指标 |
| Docking Score (DS) | 最优分子的 Vina docking score | 优化效果 |
| Convergence Speed | 达到目标 DS 所需的迭代次数 | 效率 |
| QED | 最优分子的 QED | 类药性 |
| SA Score | 最优分子的合成可及性 | 合成难度 |
| Tanimoto Similarity | 与起始分子的相似度 | 结构保守性 |
| Diversity | 所有成功分子间的平均距离 | 探索广度 |

### 5.2 PMO Benchmark 指标

| 指标 | 定义 |
|------|------|
| AUC Top-10 | Top-10 分子得分的 AUC |
| Sum Score | 23 个任务的 AUC Top-10 之和 |
| Oracle Efficiency | 达到给定阈值所需的 oracle calls |

### 5.3 Attribution 质量指标

| 指标 | 定义 |
|------|------|
| Attribution Accuracy | 被选中 remask 的片段中，确实是最差片段的比例 |
| Score Improvement Rate | remask 后得分提升的概率（vs random） |
| Fragment Turnover | 被替换片段在 population 中的更新率 |

---

## 6. 可视化设计

### 6.1 主结果图

**Figure 1: Lead Optimization 成功率对比（柱状图）**
- X 轴：5 个 target × 3 个起始分子
- Y 轴：成功率 (%)
- 分组：Random vs Attribution-QED vs Attribution-Combined
- 包含误差棒（3 seeds）

### 6.2 收敛曲线

**Figure 2: 优化过程中最优 Docking Score 的变化**
- X 轴：迭代次数
- Y 轴：当前最优 DS
- 多条线：不同方法
- 阴影区域：3 seeds 的标准差
- 每个 target 一个子图（5 panels）

### 6.3 Fragment Attribution 可视化

**Figure 3: 分子片段贡献热力图**
- 展示 3-5 个代表性分子
- 每个片段用颜色编码 attribution score（红色=差，蓝色=好）
- 用箭头标注被选中 remask 的片段
- 对比 random 选的 vs attribution 选的

示意：
```
[Fragment 1] . [Fragment 2] . [Fragment 3] . [Fragment 4]
  ■ 0.82        ■ 0.35        ■ 0.91        ■ 0.12
  (keep)        (candidate)    (keep)        ← remask this
```

### 6.4 Temperature 消融图

**Figure 4: Attribution Temperature 对成功率的影响**
- X 轴：temperature (0, 0.25, 0.5, 1.0, 2.0, ∞=random)
- Y 轴：成功率
- 展示最优 temperature 的位置

### 6.5 计算开销分析

**Figure 5: 时间开销分解（堆叠柱状图）**
- 每根柱子代表一个方法
- 分段：Attribution 计算时间 / MDLM 生成时间 / Oracle 评估时间
- 展示 attribution 开销占比极小

### 6.6 Population 演化可视化

**Figure 6: 化学空间探索轨迹（t-SNE）**
- 将所有生成的分子投影到 2D（Morgan fingerprint → t-SNE）
- 颜色编码：按迭代轮次着色
- 对比 Random vs Attribution 的探索轨迹
- 展示 attribution 更集中地向高分区域收敛

### 6.7 片段选择分布

**Figure 7: 被 remask 的片段位置分布（直方图）**
- X 轴：片段在 SAFE 中的位置索引
- Y 轴：被选中 remask 的频率
- 对比 Random（均匀分布）vs Attribution（偏向特定位置）

---

## 7. 预期结果与风险分析

### 7.1 预期收益

| 指标 | 预期提升 | 理由 |
|------|----------|------|
| Lead Opt 成功率 | 86.7% → 90-95% | 减少无效 remask |
| 收敛速度 | 加快 30-50% | 每次 remask 更有信息量 |
| PMO Sum Score | +0.3~0.8 | 更高效的化学空间探索 |

### 7.2 风险与缓解

| 风险 | 可能性 | 缓解措施 |
|------|--------|----------|
| 代理 scorer 与真实 oracle 不一致 | 中 | 用 stochastic 采样保留探索性 |
| 过度利用，多样性下降 | 低-中 | 引入 temperature > 0 |
| 移除片段后无法构成有效分子 | 低 | 已处理（赋 -inf） |
| 计算开销增加 | 极低 | QED/SA 计算 ~1ms，可忽略 |

### 7.3 兜底策略

如果 attribution 效果不如预期：
1. 先检查是否所有分子的片段贡献确实均匀（那就说明方法理论上无法提升）
2. 尝试其他 attribution 方法（attention-based, gradient-based）
3. 退化为 ε-greedy：(1-ε) 概率用 attribution，ε 概率用 random

---

## 8. 时间规划

| 阶段 | 任务 | 预计时间 |
|------|------|----------|
| Week 1 | 实现 attribution-based remask（代码修改） | 2 天 |
| Week 1 | 单元测试 + 小规模验证 | 1 天 |
| Week 2 | Lead Optimization 全量实验 | 3-4 天（含 GPU 计算） |
| Week 2-3 | PMO Benchmark 实验 | 3-4 天 |
| Week 3 | 消融实验 | 2-3 天 |
| Week 4 | 可视化 + 结果分析 + 文档撰写 | 3-4 天 |

**总计：约 3-4 周**

---

## 9. 文件修改清单

| 文件 | 修改内容 |
|------|----------|
| `src/genmol/sampler.py` | 添加 `_compute_fragment_attribution` 方法；修改 `remask` 和 `mask_modification` |
| `scripts/exps/lead/run.py` | 在 `generate` 中传入 scorer 和 attribution_temp 参数 |
| `scripts/exps/pmo/main/genmol/run.py` | 同上 |
| `scripts/exps/pmo/main/genmol/hparams.yaml` | 添加 attribution_temp 超参数 |
| `scripts/exps/lead/eval.py` | 添加收敛速度评估 |
| 新建 `scripts/exps/analysis/` | attribution 可视化脚本 |

---

## 10. 当前实验记录

### 10.1 当前没有正在运行的实验

当前没有 `scripts/exps/lead/run.py` 或 `scripts/exps/pmo/run.py` 任务在继续运行。最近完成的是一个小规模 lead optimization sanity comparison。

### 10.2 Lead Optimization 小规模对比：PARP1 / idx 0 / threshold 0.4 / seed 0

**任务设置**

| 项 | 值 |
|---|---|
| Task | Lead optimization |
| Target | `parp1` |
| Start molecule index | `0` |
| Similarity threshold | `0.4` |
| Seed | `0` |
| `num_gen` | `100` |
| `num_iter` | `10` |
| Model checkpoint | `../genmol-0/ckpts/model.ckpt` |
| Device | GPU (`CUDA_VISIBLE_DEVICES=1`) |

**重要修正**

原始 `lead/run.py` 在初始化 population 前没有固定 Python / NumPy 随机种子，而初始 population 来自 `cut(self.start_smiles)`。`cut()` 内部使用 `random.choice()`，导致同一 seed 的不同运行可能切出不同数量的初始 fragments。

已在 `GenMolOpt.__init__` 开头加入：

```python
random.seed(self.args.seed)
np.random.seed(self.args.seed)
```

修正后，Random baseline 和 Attribution run 都从相同初始条件开始：

```text
Initial population: 4 frags
```

**对比方法**

| 方法 | 命令关键参数 | 结果文件 |
|---|---|---|
| Random baseline | `--remask_strategy random` | `scripts/exps/lead/results/parp1_id0_thr0.4_0.csv` |
| Population attribution | `--remask_strategy attribution --attribution_scorer population --attribution_temp 0.5` | `scripts/exps/lead/results/parp1_id0_thr0.4_0_attribution_population_t0p5.csv` |

Random baseline 命令：

```bash
CUDA_VISIBLE_DEVICES=1 python -u scripts/exps/lead/run.py \
  -o parp1 -i 0 -d 0.4 -s 0 \
  -m ../genmol-0/ckpts/model.ckpt \
  --num_gen 100 --num_iter 10 \
  --remask_strategy random
```

Population attribution 命令：

```bash
CUDA_VISIBLE_DEVICES=1 python -u scripts/exps/lead/run.py \
  -o parp1 -i 0 -d 0.4 -s 0 \
  -m ../genmol-0/ckpts/model.ckpt \
  --num_gen 100 --num_iter 10 \
  --remask_strategy attribution \
  --attribution_scorer population \
  --attribution_temp 0.5
```

**结果**

| 方法 | Uniqueness | Top DS | Top molecule |
|---|---:|---:|---|
| Random baseline | 0.898 | 10.9 | `CC(C)(NC(=O)c1ccc(O)cc1C#N)c1ccc2c(c1)CNC(=O)c1cccn1-2` |
| Population attribution, temp=0.5 | 0.901 | 11.1 | `CCCc1ccc(C(=O)N2Cc3cc4c(cc3OC2=O)-n2cccc2C(=O)NC4)cc1` |

**结论**

在这个固定 seed 的小规模对比中，Population attribution 略优于 Random baseline：

- Top DS: `10.9 -> 11.1`
- Uniqueness: `0.898 -> 0.901`

这是一个 positive sanity check，但还不能作为整体结论。下一步需要至少扩展到多个 seeds 和多个 start molecules。

### 10.3 非严格对比记录：seed 修复前的结果

seed 修复前跑过两组 attribution 结果，但由于初始 population 数量不一致，严格可比性不足。这些结果已移动到：

```text
scripts/exps/lead/results/seed_unfixed/
```

其中观察到：

| 方法 | Initial population | Uniqueness | Top DS |
|---|---:|---:|---:|
| Random baseline | 4 frags | 0.890 | 11.3 |
| QED greedy attribution | 4 frags | 0.881 | 11.1 |
| Population attribution, temp=0.5 | 6 frags | 0.892 | 10.8 |

这组结果主要用于发现两个问题：

1. QED attribution 与 docking objective 不对齐。
2. 初始 `cut()` 随机性必须在初始化前固定 seed，否则对比不公平。
