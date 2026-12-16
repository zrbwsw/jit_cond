# PixelCond 两阶段图像生成实验

本项目主要在 ImageNet 256×256 上研究两阶段生成。冻结的 RAEv2 DDT-XL 先生成语义 patch tokens，JiT 或 PixelDiT2 再用这些 tokens 引导像素空间的去噪，直接生成 RGB 图像。

**继续 PixelDiT2-H/16 实验**请先读 [Table 10 的 E80 CFG sweep 交接说明](TABLE10_SWEEP.md)。截至 2026-12-16，六个方法已有 19 组完整的离线 50K 结果。还需测试全层无 REPA 的 CFG 1.4、全层 + REPA 的 1.4 和第 4–7 层 + REPA 的 1.3。每个方法独立选择最佳 CFG。

## 1. 仓库结构

| 目录 | 作用 |
| --- | --- |
| [JiT](JiT/README.md) | 像素空间 JiT 基线，包含 RGB flow matching、AdaLN 和 Heun 采样。 |
| [RAEv2](RAEv2/README.md) | DINO 特征归一化、decoder 和语义空间 DDT 的实现与配置。 |
| [PixelDiT](PixelDiT/README.md) | PixelDiT 和 PixelDiT2 基线，提供 H 主干及 REPA 实现。 |
| `jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01/` | JiT-B/16 的 clean、noised、pred、缓存及 CFG 消融，也支持 JiT-L/16。 |
| `jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer/` | 只在指定 JiT blocks 注入 patch AdaLN 的消融，默认 blocks 4–7。 |
| [`jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate/`](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate/README.md) | 每个选中 block 对当前图像 patch 做平均池化，预测逐样本的 grounding 系数。 |
| [IG-pred](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred/README.md) 和 [IG-pred + REPA](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred_repa/README.md) | JiT-B 的单步 IG 预测及特征对齐实验。 |
| [Grounding only](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_grounding_only/README.md) 和 [真实图像 grounding](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_gd/README.md) | 分别检验移除 Pixel 类别条件、改用真实图像语义特征的影响。 |
| [PixelDiTv2_cond_RAEv2](PixelDiTv2_cond_RAEv2/README.md) | 早期 PixelDiT2-H/16 grounding 与 REPA 对照实验。 |
| [PixelDiT2-H/16 IG-pred](PixelDiTv2_cond_RAEv2_select_layer_patch_gate_ig_pred/README.md) | Table 10 的选层、patch gate、独立 dropout 及 REPA 消融。 |
| [RAEv2_FD_posttrain](RAEv2_FD_posttrain/README.md) 和 [RAEv2_Image_FD_SIM](RAEv2_Image_FD_SIM/README.md) | 分别在 latent 空间和图像空间进行一步生成的 FD 后训练。 |
| [TABLE10_SWEEP.md](TABLE10_SWEEP.md) | E80 断点、离线采样、下一档 CFG 及停止条件。 |
| [exp1113.tex](exp1113.tex) 和 [exp.md](exp.md) | 论文表格源码及历史实验记录。 |

各实验的训练与采样入口见对应目录内的 README。

## 2. 核心方法

### 2.1 训练时的条件构造

```text
clean RGB [-1,1]
  → (x + 1) × 0.5，转为 [0,1]
  → ImageNet mean/std normalization
  → frozen DINOv3-L k=7 encoder
  → RAEv2 stats mean/var z-score normalization
  → normalized latent [B,1024,16,16]
  → 可选 corruption / DDT prediction
  → 展平为 [B,256,1024] patch tokens
  → W_g 映射到 Pixel hidden size
```

三种条件模式：

- **clean**：直接使用 clean latent tokens，不加噪。
- **noised**：使用 `z_cond = t_dino_pixel * clean + (1 - t_dino_pixel) * noise`。
- **pred**：先按 noised 构造 latent，再由 frozen RAEv2 DDT 做一次 clean x-prediction，使用预测 tokens。

基础模型使用以下 Pixel 条件。选层实验只在指定层加入 grounding，patch gate 实验还会用当前层预测的标量缩放该项。

```text
cond = E_pixel(t_pixel) + E_y(y) + W_g(z_cond)
```

`t_dino_pixel` 只用于 corruption 或 DDT 调用，**不作为额外 embedding 注入 Pixel condition**。以下时间参数适用于 JiT 的 `_01` 系列。

- `--t_dino_pixel_left` / `--t_dino_pixel_right`：默认 `0.75` / `1.0`，即 `U[0.75,1)`；
- `--t_dino_pixel`：设置固定值并覆盖区间，例如 `0.5` 表示 50% clean + 50% noise；
- 旧 `noise_beta_dino_pixel` 只用于兼容未显式设置左端点的情况。

### 2.2 推理时的条件构造

```text
class labels
  → frozen RAEv2 DDT EMA 完整采样
  → normalized latent tokens
  → Pixel Heun sampling
  → RGB images
```

RAEv2 DDT 生成的 latent 在每个样本的全部 Pixel steps 中固定复用。clean/noised/pred 的推理默认都不再加噪，也不使用额外 DINO time embedding。`_01` 可通过 `--sample_t_dino_pixel` 或 `--sample_t_dino_pixel_left/right` 对 RAEv2 采样 latent 可选加噪；加噪后直接送入 Pixel，不再做第二次 DDT prediction。

`_01` 也支持 `--cache_raev2_latents --latent_cache_dir DIR` 只运行 RAEv2 采样，按 `00000.pt` 至 `49999.pt` 保存每个图片索引对应的 latent；Pixel 评估传入同一个 `--latent_cache_dir DIR` 即可复用缓存，进行不同采样噪声和 CFG 的对照，不再重复运行 RAEv2。缓存默认位于对应 Pixel 实验目录的 `latent_cache/`，不上传 GitHub。

RAEv2 decoder 不参与这条 Pixel 路线；最终 RGB 由 Pixel 模型生成，而不是由 RAE decoder 解码。

## 3. 实验目录的职责

### `jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01`

JiT-B/16 ablation：

- frozen RAEv2 DDT-XL 作为 latent-space semantic DiT，不在本目录训练 Stage 1；
- Stage 2 为 Pixel-space JiT-B/16；
- 支持 clean / noised / pred；
- 支持 `MODEL=JiT-L/16`，RAEv2 的 1024 维 latent 可直接经 `grounding_proj` 映射到 JiT-L 的 1024 hidden size，无需新增线性层；
- Pixel 对每个样本独立丢弃 label 和 grounding。两路概率由 `--label_drop_prob` 和 `--grounding_drop_p` 设置，默认均为 0.1。采样使用 `--cfg_branches_pixel 正分支 参考分支`。

主要文件：

- `main_jit.py`：训练、resume、在线/离线评估入口及时间参数；
- `denoiser.py`：clean/noised/pred grounding、RGB flow loss 和两阶段采样；
- `model_jit.py`：JiT-B/L/H 主干和 patch-level AdaLN；
- `raev2_latent_sampler.py`：RAEv2 DDT 单步 pred 与完整采样；
- `stage1/dinov3_k7_encoder.py`：DINOv3-L k=7 特征聚合和 latent normalization；
- `checkpoint_io.py`：checkpoint、EMA 和配置兼容检查；
- `sh/`：训练与采样脚本；
- `tests/`：条件、时间、dropout、EMA、checkpoint 和采样测试。

### `jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer`

指定层 patch AdaLN 消融：

- 从 `_01` 派生，默认 JiT-B/16、pred、`U[0.75,1)`、80 epoch；
- 默认 `GROUNDING_LAYERS="4 5 6 7"`，只在第 5–8 个 block 对 image patch 注入 `t+y+W_g(g_i)`；
- 其他 block、类别前缀 token 和 Final Layer 使用全局 `t+y`，但选中层的残差特征会继续传播；
- `model_jit.py` 实现选层，`sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_4567_e80.sh` 为已完成实验的训练入口，checkpoint 会记录并校验层号。

### `jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate`

沿用 `_select_layer` 的选层、训练和 CFG 接口。每个选中层对当前图像 patch 求均值，通过独立的两层 MLP 和 sigmoid 得到一个标量，仅缩放该样本的 grounding 项。默认 `[4,5,6,7]`，训练和采样输出使用 `patch-gate` 实验名。

### `PixelDiTv2_cond_RAEv2`

PixelDiT2-H/16 scale 实验：

- 使用 PixelDiT2-H 主干、patch embedding、RoPE、context tokens 和 REPA；
- 保留 `L = L_fm + 0.5 * L_cos`；
- clean/noised/pred 均不使用额外 DINO time embedding；
- 训练时独立丢弃 label 和 grounding，默认概率各为 0.1。早期 H 实验也使用过 0.1 和 0；
- 采样默认使用 `v_1_1 / v_0_0`，也可选择四个分支中的任意两个不同分支。
- RAEv2 DiT 和 Pixel DiT 分阶段显示采样进度，仅 rank 0 输出。

主要文件：

- `main_jit.py`：H 训练、resume、评估和 CFG 参数；
- `denoiser.py`：grounding、FM + REPA loss、CFG 和 Pixel sampling；
- `pixeldit2_c2i.py`：PixelDiT2-H 主干；
- `modules.py`：与上游 PixelDiT2 一致的基础模块；
- `repa.py`：DINOv2-B/14 teacher、projection 和 cosine loss；
- `raev2_latent_sampler.py`：RAEv2 DDT pred、完整采样和进度条；
- `sh/`：GPU 训练与采样脚本；
- `tests/`：H 条件、REPA、CFG、进度和 checkpoint 测试。

### `PixelDiTv2_cond_RAEv2_select_layer_patch_gate_ig_pred`

Table 10 比较了三种 grounding 位置，每种各训练一对开启和关闭 REPA 的模型。层号从 0 开始。REPA 对齐 block 7 的输出，teacher 为 DINOv2-B/14，权重为 0.5。三种配置分别在 blocks 4–7、blocks 12–19、全部 32 个 blocks 加 final AdaLN 注入 grounding。训练时使用 DINOv3-L k=7、单步 IG-pred 和独立 dropout。

六个模型统一使用 E80 快照。比较时固定语义采样器、Pixel 步数、种子和样本数，只对 Pixel CFG 做步长 0.1 的搜索。每个方法都在自己的最低 FID 附近补齐相邻两档，随后比较同一 grounding 位置下 REPA 对 FID、IS 和 FDR6 的影响。

## 4. 常用脚本

在对应实验目录执行。

### JiT-B/16

```bash
# noised，默认 U[0.75,1)
CONDITION_MODE=noised EPOCHS=80 bash sh/train_pixel_raev2.sh

# pred，uniform / fixed / 扩大噪声区间的已完成实验
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_e80.sh
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_pred_e80.sh
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.5_1_pred_e80.sh

# 固定 t_dino_pixel=0.5
T_DINO_PIXEL=0.5 CONDITION_MODE=pred EPOCHS=80 bash sh/train_pixel_raev2.sh
```

### PixelDiT2-H/16 的早期对照实验

下列命令在 `PixelDiTv2_cond_RAEv2/` 中执行。

```bash
# 已完成实验：默认 GPU2、80 epoch、定期评估
bash sh/stage1_dinov3l_k7_raev2_stage2_pixeldith_e80.sh

# E60 keep-grounding 对照采样，默认 GPU1
bash sh/sample_e60_keep_grounding_gpu1.sh
```

可通过 `GPU_HOST=agent-gpu-l2-1` 或 `GPU_HOST=agent-gpu-l2-2` 覆盖默认节点，通过 `RESUME=/path/to/checkpoint-last.pth` 续训。新实验默认从 scratch，输出目录已存在时脚本会拒绝覆盖，除非明确设置 resume。

### PixelDiT2-H/16 的 E80 离线 sweep

从仓库根目录预览全层无 REPA 的下一档参数。该入口在 GPU 节点直接运行，无需原集群的 SSH 别名。

```bash
cd PixelDiTv2_cond_RAEv2_select_layer_patch_gate_ig_pred
python sh/sample_e80_remote.py all 1.4 --dry-run
```

[交接说明](TABLE10_SWEEP.md) 包含下载、校验、正式采样和中断恢复步骤。每次运行只处理一个断点的一档 CFG。

## 5. 输出、日志和 GitHub 上传约定

训练输出位于各实验目录的 `checkpoints/<experiment>/`：

- `checkpoint-last.pth`：断点续训；
- `checkpoint-<epoch>.pth`：按脚本间隔保存的持久 checkpoint；
- `train.log`：训练日志；
- `eval_*/sampling.log`：评估与采样日志；
- `eval_*/offline_metrics.json` 保存完整采样后的离线指标，`sampling.json` 记录采样参数和断点信息。
- 其他 queue / keepalive 日志按脚本命名。

上传约定：

- **上传**：代码、脚本、配置、测试、文档和 `.log`；
- **不上传**：`.pth`、`.pt`、其他 checkpoint、TensorBoard event、采样图片和缓存文件；
- 正在写入的日志以提交时的快照为准，不会自动实时同步。

## 6. 修改代码时的注意事项

1. 保持 RAEv2 DDT 和 DINO encoder frozen，不要把它们加入 Pixel optimizer 或 EMA。
2. 不要重新引入 `t_dino_pixel` embedding；corruption time 与 Pixel time 是不同概念。
3. 保持 clean RGB 先由 `[-1,1]` 转为 `[0,1]`，再进行 ImageNet normalization 和 DINO 编码。
4. 训练和采样的 latent normalization 必须与 RAEv2 stats 一致，checkpoint 会校验统计文件 SHA-256。
5. 各实验使用相同的 Pixel CFG 记法。`v_y_g` 的第一位控制类别，第二位控制 grounding。`--cfg_branches_pixel v_1_1 v_0_1` 表示两路共享 grounding，只在类别方向进行引导。
6. 不要改变 RAEv2 / Pixel sampler、CFG 或 interval，除非实验目的就是修改它们。
7. `JiT-L/16` 只用于 `_01` 的模型规模消融，不要误用于 PixelDiT2-H 目录。
8. 修改后先运行测试和 dry-run，再启动真实训练；正在运行的旧 Python 进程不会热加载新代码。

## 7. 验证与实验文档

```bash
python -m pytest -q tests
for script in sh/*.sh; do bash -n "$script"; done
```

在对应实验目录执行上述检查。模型测试需要可用的 GPU 环境。历史记录见 [exp.md](exp.md)，论文表格见 [exp1113.tex](exp1113.tex)。Table 10 本轮交接以 [E80 sweep 说明](TABLE10_SWEEP.md) 和每次评估的原始指标为准。
