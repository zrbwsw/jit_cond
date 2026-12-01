# PixelCond：Semantic → Pixel 生成实验

本项目研究两阶段图像生成：先由冻结的语义生成模型产生 patch-level latent tokens，再用这些 tokens 条件化 Pixel-space JiT / PixelDiT，直接生成 RGB 图像。

实验以 ImageNet `256×256` 为主。仓库包含基线源码、六个实验目录和实验文档。

## 1. 仓库结构

| 目录 | 作用 |
| --- | --- |
| `JiT/` | Follow 的 pixel-space JiT 基线源码，包含原始 RGB flow-matching、AdaLN 和 Heun sampler。 |
| `RAEv2/` | Follow 的 RAEv2 源码：DINO feature space、统计值、decoder，以及 Stage 2 latent-space DDT。 |
| `PixelDiT/` | Follow 的 PixelDiT / PixelDiT2 源码，提供 PixelDiT2-H 主干和 REPA 逻辑。 |
| `jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01/` | JiT-B/16 的 clean、noised、pred、缓存及 CFG 消融，也支持 JiT-L/16。 |
| `jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer/` | 只在指定 JiT blocks 注入 patch AdaLN 的消融，默认 blocks 4–7。 |
| [`jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate/`](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate/README.md) | 每个选中 block 对当前图像 patch 做平均池化，预测逐样本的 grounding 系数。 |
| [`jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred/`](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred/README.md) | 沿用 Table 12 的 patch gate，训练时用冻结 DDT 的单次 full/base 预测按采样区间做 IG，生成配对的 grounding tokens。 |
| [`jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_grounding_only/`](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_grounding_only/README.md) | RAEv2 DDT-XL 按类别生成 grounding，Pixel JiT 仅接收 grounding，在 `v_0_1` 与 `v_0_0` 之间做 CFG。 |
| `PixelDiTv2_cond_RAEv2/` | PixelDiT2-H/16 + RAEv2 grounding + REPA 的 scale 实验。 |
| `exp1113.tex` | 最新实验表格，当前为 Table 1–14 和两张参考附表。 |
| `exp.md` | 与 `.tex` 对应的实验结果说明、当前进度和表格阅读约定。 |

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

Pixel 条件统一为：

```text
cond = E_pixel(t_pixel) + E_y(y) + W_g(z_cond)
```

`t_dino_pixel` 只用于 corruption 或 DDT 调用，**不作为额外 embedding 注入 Pixel condition**。时间分布可配置：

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
- 训练从初始化起独立丢弃 label 和 grounding，默认概率各为 0.1。Table 11 的历史 H 实验使用了 0.1 和 0；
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

### PixelDiT2-H/16

```bash
# 已完成实验：默认 GPU2、80 epoch、定期评估
bash sh/stage1_dinov3l_k7_raev2_stage2_pixeldith_e80.sh

# E60 keep-grounding 对照采样，默认 GPU1
bash sh/sample_e60_keep_grounding_gpu1.sh
```

可通过 `GPU_HOST=agent-gpu-l2-1` 或 `GPU_HOST=agent-gpu-l2-2` 覆盖默认节点，通过 `RESUME=/path/to/checkpoint-last.pth` 续训。新实验默认从 scratch，输出目录已存在时脚本会拒绝覆盖，除非明确设置 resume。

## 5. 输出、日志和 GitHub 上传约定

训练输出位于各实验目录的 `checkpoints/<experiment>/`：

- `checkpoint-last.pth`：断点续训；
- `checkpoint-<epoch>.pth`：按脚本间隔保存的持久 checkpoint；
- `train.log`：训练日志；
- `eval_*/sampling.log`：评估与采样日志；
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

实验结果和当前进度统一查看：

- [exp.md](exp.md)：结果说明、未完成项和比较口径；
- [exp1113.tex](exp1113.tex)：正式表格。

当前重点结论包括 pred-B 的改进，以及 H 使用 keep-grounding 后相比默认 skip-grounding 的显著提升。具体数值以最新日志和 `exp.md` 为准，不在本 README 中静态维护。
