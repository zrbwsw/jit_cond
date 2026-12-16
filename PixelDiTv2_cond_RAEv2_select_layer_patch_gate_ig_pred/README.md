# PixelDiTv2_cond_RAEv2_select_layer_patch_gate_ig_pred

在 `PixelDiTv2_cond_RAEv2` 的 JiT 训练框架、原始 PixelDiT2-H/16 主干和 REPA 损失上，迁移 JiT-B 最佳配置中的指定层 patch gate、独立条件 dropout 和 IG-pred。

主干为 **1280 hidden、16 heads、32 blocks**。默认对照在零基索引 **4–7** 注入 grounding。中间八层 no-REPA 实验使用索引 **12–19**（第 13–20 层）。

## 条件构造

- 训练图像经过 `[0,1]` 和 ImageNet normalization 后输入冻结的 DINOv3-L k=7 encoder，得到 normalized clean latent。
- 默认 `condition_mode_pixel=pred`，以 `t_dino_pixel ~ U[0.75,1)` 构造 `z = t * clean + (1-t) * noise`。
- 冻结的 RAEv2 DDT-XL 接收 `rae_t=1-t_dino_pixel`，一次前向返回 `(full, base)` clean predictions。`rae_t` 在 `[0.1,1]` 内时使用 `base + 1.78 * (full-base)`，区间外使用 `full`，与官方 IG 配置一致。
- Pixel 条件不包含 `t_dino_pixel` embedding。latent 按 `[B,1024,16,16] -> [B,256,1024]` 展开，经 `Linear(1024,1280)` 投影。
- 仅 `--grounding_layers` 指定的 blocks 使用 patch grounding。每个选中 block 对当前 image tokens 求均值，经两层 MLP 和 sigmoid 得到逐样本标量 gate，再计算 `c = t + y + gate * Proj(g)`；这是 pooled-image gate，不是每个 patch 独立的 gate。
- 未选中 blocks 与 class context token 的条件为 `t+y`。Final Layer 默认使用 `t+y`，启用 `--grounding_final` 后使用自己的 patch gate。各层都保留 PixelDiT2 的条件外层 SiLU。
- label 与 grounding 独立 dropout，默认概率均为 0.1。

## REPA 位置

REPA 保持原始 `repa_align_layer=8`。代码在 `patch_blocks[8 - 1]` 完成前向后取输出，即 **第 8 个 Transformer block 的输出**，再送入 REPA projection，与冻结 DINOv2-B/14 teacher 计算 cosine loss。

H/16 的 `in_context_start=8`，32 个 context tokens 在 zero-based block 8（第 9 个 block）之前插入。因此默认 REPA 特征是第 8 个 block 输出中的原始 256 个 image tokens，不包含 context tokens。grounding blocks 4–7 位于 REPA 读取位置及其前三个 block；REPA 直接对齐最后一个 grounding block（block 7）的输出，与 JiT-B 的相对位置一致。

## 采样

RAEv2 按官方配置生成一次 latent，并复用于整条 Pixel Heun-50 轨迹。Pixel CFG 默认使用 `v_1_1 / v_0_0`、scale 2.0、区间 `[0.1,1.0]`。

### 在其他机器上继续 Table 10 的 E80 sweep

在完整的 `jit_cond` 仓库中进入本目录。将下载的 `checkpoints/` 放在这里，保留实验名和 `checkpoint-80.pth` 文件名。新入口直接在分配到的单机 8 卡节点执行，复用仓库里的 RAEv2 和 JiT 离线评估器。后文的 GPU1 / GPU2 调度脚本依赖原集群和仓库外的 `scripts/run_on_gpu.sh`。

准备匹配的 Python 环境和离线资源。原实验使用 Python 3.10、PyTorch 2.7.0+cu126、torchvision 0.22.0+cu126、timm 1.0.17 和 torch-fidelity 0.4.0b0。还需安装 numpy、scipy、Pillow、einops、omegaconf、PyYAML、tensorboard、tqdm、huggingface_hub 和 safetensors。

- `RAEV2_MODELS_ROOT` 下需有 `stage1/imagenet/dinov3l-k7/stats.pt` 和 `stage2/imagenet/dinov3l-k7/checkpoint.pt`，见 [RAEv2 权重说明](../RAEv2/README.md)。
- `NANOGEN_EVALS_ROOT` 指向包含六个提取器和 ImageNet 参考统计的 [离线评估缓存](../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred_repa/evaluation/README.md)。脚本会在采样前检查资源。

```bash
export RAEV2_MODELS_ROOT=/path/to/pretrain_models/RAEv2
export NANOGEN_EVALS_ROOT=/path/to/nanogen-evals
python sh/sample_e80_remote.py all 1.4 --dry-run
python sh/sample_e80_remote.py all 1.4    # 0–31 + final
python sh/sample_e80_remote.py allr 1.4   # 0–31 + final + DINOv2-B REPA
python sh/sample_e80_remote.py 47r 1.3    # 4–7 + DINOv2-B REPA
```

每条命令测一档 Pixel CFG。每卡生成 batch 16，seed 0，RAEv2 Euler-100、CFG 1.0、IG 1.78，Pixel Heun-50，IG 与 Pixel CFG 区间均为 `[0.1,1]`。50K 张图的 FID、IS、FDR6 保存在断点旁 `eval_checkpoint-80_*/offline_metrics.json`。按未舍入的 FID 选最低点，步长 0.1，继续补测最低点两侧缺失的档位。

首次在新机器上运行会从零生成该档的 50K 张图片。若同一台机器上的任务中断，保持路径、权重和采样参数不变，再次执行原命令即可校验并补采已有图片。已完成的评估会复用指标。

## 训练与采样脚本

```bash
bash sh/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_4567_patch_gate_inddrop_e80.sh
bash sh/sample_pixeldith_ig_pred_e80_cfg2.0.sh
```

两个脚本均支持 `--dry-run`。训练默认 `agent-gpu-l2-2`，独立采样默认 `agent-gpu-l2-1`，可用 `GPU_HOST` 覆盖。默认单机 8 卡、每卡 batch 64、accumulation 2，global batch 1024；其余学习率、warmup、EMA、projection dropout 和 REPA 设置继承 PixelDiTv2。

训练脚本默认 80 epoch，每 20 epoch 在线采样 50K 并计算 FID/IS，每 epoch 刷新 `checkpoint-last.pth`，每 20 epoch 保存编号 checkpoint。设置 `RESUME=/path/to/checkpoint-last.pth` 可续训；新训练不会覆盖已存在的输出目录。

默认实验目录：

`checkpoints/stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-4567-patch-gate-inddrop-e80/`

### 中间八层 no-REPA

从本实验目录运行以下训练入口。它使用 IG-pred、独立 dropout 和每层独立 gate，`repa_weight=0`，只优化 FM loss。训练和在线评估使用相同的八层配置。

```bash
bash sh/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_12to19_patch_gate_inddrop_norepa_e80.sh
```

独立采样时，指定该实验的 checkpoint 和相同的层索引：

```bash
CHECKPOINT="$PWD/checkpoints/stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-12to19-patch-gate-inddrop-norepa-e80/checkpoint-80.pth" \
GROUNDING_LAYERS="12 13 14 15 16 17 18 19" bash sh/sample_pixeldith_ig_pred_e80_cfg2.0.sh
```

GPU2 的 E80 半步数离线评估使用 RAEv2 Euler 50 步、Pixel Heun 25 步。它沿用 JiT 的离线评估器，对同一批 50K 张 PNG 计算 FID、IS 和 FDr6。

```bash
bash sh/sample_pixeldith_ig_pred_12to19_norepa_e80_euler50_heun25_gpu2.sh
```

结果在该 checkpoint 旁的 `eval_*_raev2_euler50_pixelheun25_image50000/offline_metrics.json`，包含 `metrics.fdr6` 和六个分项。该目录的 `image_dir.txt` 记录 PNG 路径。采样完成后可重跑同一脚本复用这些图，也可用 `IMAGES_DIR` 指向已有的 50K 图像目录。

#### GPU1 续采 E80、Pixel CFG 1.5

在开发机本实验目录执行下面的命令。加 `--dry-run` 可只预览参数。该脚本通过开发机 tmux 调用 GPU1。若 GPU1 仍有保底推理或其他计算进程，脚本会退出，待节点释放后再执行同一命令。

```bash
bash sh/resume_sample_12to19_norepa_e80_cfg1.5_gpu1.sh
```

脚本固定使用原目录 `epoch80-cfg1.5-8ogno_na`、8 卡、每卡 16 张、seed 0、RAEv2 Euler 100 步（IG 1.78）和 Pixel Heun 50 步。首次续采核对 `sampling.log`，后续核对 PNG 目录内的 `sampling.json`。采样器检查每张已有 PNG，按原批次推进随机数，只补写缺失或损坏的图片。启动和采样进度分别写入原评估目录的 `resume_launcher.log` 和 `sampling.log`。集齐 50,000 张后自动计算 FID、IS 和 FDR6，结果写入 `offline_metrics.json`。若仅评估中断，重跑会复用 `image_dir.txt` 指向的完整图片集。

通用入口 `sh/sample_pixel.sh` 在离线模式下支持 `--samples_only --resume_samples <原PNG目录>`，需保持原采样参数和 `--output_dir`。训练续训仍使用 `--resume`。

在 GPU1 从 E80 续训至 E160（可追加 `--dry-run` 预览）：

```bash
bash sh/resume_pixeldith_ig_pred_12to19_patch_gate_inddrop_norepa_e80_to_e160_gpu1.sh
```

首次从 E80 目录的 `checkpoint-80.pth` 恢复模型、EMA 和优化器，继续训练第 81–160 个 epoch。日志和新权重写入独立的 `checkpoints/stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-12to19-patch-gate-inddrop-norepa-e160/`。每个 epoch 刷新 `checkpoint-last.pth`，再次执行同一脚本会从该文件恢复。默认在 E100、E120、E140、E160 保存编号权重并进行在线 50K 评估。

### 全层 grounding（含 Final Layer），no-REPA

`ig_pred_all_` 在 32 个 blocks（零基索引 0–31）及 Final Layer 的 image patch AdaLN 上使用 IG-pred grounding。33 个 gate 各自独立。Final Layer 在移除 class context tokens 后，用最后一层 image tokens 的均值计算 gate。训练采用 80 epoch，label 与 grounding 独立 dropout，概率均为 0.1。

```bash
bash sh/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_all_patch_gate_inddrop_norepa_e80.sh
```

默认输出在 `checkpoints/stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-all-patch-gate-inddrop-norepa-e80/`。独立采样时，向 `sh/sample_pixel.sh` 传入该实验的 `--checkpoint` 和 `--grounding_layers {0..31} --grounding_final`（Bash）。

### 中间八层 + DINOv2-B/14 REPA

从本实验目录启动（可追加 `--dry-run` 预览）：

```bash
bash sh/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_12to19_patch_gate_inddrop_repa_dinov2b_e80.sh
```

默认在 GPU2 从头训练 80 个 epoch。grounding 仍使用 DINOv3-L k=7 的 IG-pred，仅注入零基索引 12–19。REPA 沿用 4–7 对照的设置：冻结 DINOv2-B/14 teacher，对齐第 8 个 block（索引 7）的输出，总损失为 `L_FM + 0.5 * L_cos`。因此本组的 REPA 读层位于第一个 grounding block 之前。默认输出为 `checkpoints/stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-12to19-patch-gate-inddrop-repa-dinov2b-e80/`。

主要实现位于 `pixeldit2_c2i.py`（中间层、gate 和 REPA 特征位置）、`modules.py`（gate 模块）、`denoiser.py`（独立 drop、FM/REPA 和 Pixel CFG）、`raev2_latent_sampler.py`（IG-pred 与 RAEv2 采样）。运行 `python -m pytest -q tests` 可执行合成张量回归测试。
