# RAEv2 DDT-XL 的一步图像 FD-SIM 后训练

输入是高斯噪声和 ImageNet 类别。生成器在 `t=1` 做一次 DDT forward，生成 `B × 1024 × 16 × 16` 的 normalized latent。CFG 固定为 1。IG=1 时取 full head 的输出并冻结 base head。IG=1.78 时，从同一次 forward 取出第 8 个 encoder block 引出的 base 预测和完整模型的 full 预测，使用 `base + 1.78 * (full - base)`，两个 head 和共享主干都接收梯度。冻结的 ImageNet k7 decoder 复用原版 `RAE.decode`，反归一化后解码并裁剪到 RGB `[0,1]`。训练时每张图经过 SigLIP2、Inception、MAE，三个 primary features 各自与真实 ImageNet 统计计算 FD。三个 `FD / (FD.detach() + 0.01)` 等权相加。

## H200 上复现 FD-Loss Table 3 的后训练设置

在本目录运行以下命令。默认使用单机 8 卡，从相同的 RAEv2 DDT-XL 预训练 EMA 权重分别训练 FD-Inception 和 FD-SIM。两组各跑 125,000 步。输出按目标分目录，同一配置重启时自动从各自的 `last.pt` 恢复。

```bash
bash scripts/table_3_iMF.sh
# 单独运行 FD-SIM
OBJECTIVE=sim bash scripts/table_3_iMF.sh
```

| 参数 | Table 3 配置 |
|---|---|
| 训练长度 | 100 epochs，每 epoch 1,250 次更新 |
| Batch | 全局 1,024，8 卡时每卡 128，每步一次 AdamW 更新 |
| 学习率 | 前 6,250 步线性 warmup 至 1e-6，随后余弦衰减至 0 |
| 优化器 | AdamW，betas 为 0.9 和 0.95，weight decay 和 grad clip 均为 0 |
| FD 统计 | 50K 张生成图初始化，初始化时每卡 64 张，特征矩 EMA β=0.999 |
| 模型权重 | EDM EMA 半衰期为 250、500、1,000 和 2,000 kimg |
| 评测 | 最后对原始权重和四份 EMA 分别生成 50K 张图，记录 FID、IS 和 FDr6 |

生成器使用 RAEv2 的 k7 latent、冻结的 RAE decoder 和 1 NFE、CFG=1、IG=1，以便对照本项目的一步生成结果。训练使用 BF16、编译后的 DDT 和原版跨卡梯度倍率。送入表征网络的训练 RGB 直接取 decoder 输出；统计初始化和离线采样将图像裁剪至 [0,1]。

集群权重与缓存路径沿用下方环境变量。多节点训练须共享模型、统计和输出目录，每个节点分别设置 `NNODES`、`NODE_RANK`、`MASTER_ADDR`、`MASTER_PORT` 并执行同一命令。默认每节点 8 卡，可用 `GPUS_PER_NODE` 覆盖，全局 batch 默认仍为 1,024。最终采样与离线评测在节点 0 执行，结果写入 `$OUTPUT_DIR/fd-{inception,sim}/eval/<权重名>/image-metrics.json`。设置 `FINAL_EVAL=0` 可只训练并导出权重。

## 本机或 H200 启动

从本目录运行 `run.sh`。训练代码从相邻的 `../RAEv2/src` 导入同仓库的官方模型。H200 同步本目录和父仓库已有的 `RAEv2/` 即可启动训练。默认单机八卡，可设 `NPROC_PER_NODE` 和 `CUDA_VISIBLE_DEVICES`。环境使用 RAEv2 的 PyTorch、torchvision、timm、transformers 和 omegaconf。运行 `metrics` 时还需要父仓库已有的 GD 目录中的 `evaluation/`。

| 环境变量 | 用途 |
|---|---|
| `PYTHON_BIN` | 训练环境的 Python（默认 `python`） |
| `RAEV2_ROOT` | RAEv2 源码和原始 configs |
| `RAEV2_MODELS_ROOT` | 含 `stage1/imagenet/dinov3l-k7/{decoder,stats}.pt`、`stage2/imagenet/dinov3l-k7/checkpoint.pt` 的模型根目录 |
| `RAE_DECODER`、`RAE_NORM_STATS`、`DDT_CHECKPOINT` | 分别显式指定这三个文件 |
| `NANOGEN_EVALS_ROOT` | 含 `huggingface/`、`torch/` 和 `stats/` 的共享资源目录 |
| `FD_STATS_DIR` | 三个 FD 参考 NPZ 所在目录，可指向解包后的 FD-Loss 官方 bundle 或 nanogen 的对应 snapshot |
| `OUTPUT_DIR`、`CHECKPOINT`、`RESUME` | 分别设置训练输出、独立采样权重和续训的 `last.pt` |

本机 4090 使用以下环境。H200 可用集群自己的模型和缓存路径覆盖这些变量。

```bash
export PYTHON_BIN=/data0/zhangruobei/anaconda3/envs/irepa/bin/python
export RAEV2_MODELS_ROOT=/data0/datasets/raev2-models-k7
export NANOGEN_EVALS_ROOT=/data0/zhangruobei/Work/Pixel_Diffusion/nanogen-evals
export OUTPUT_DIR="$PWD/outputs/ddt-xl-k7-image-fd-sim-b128"
export HF_HUB_OFFLINE=1
bash run.sh check
bash run.sh train global_batch=128
# 中断后恢复同一组超参数
RESUME="$OUTPUT_DIR/last.pt" bash run.sh train global_batch=128
```

`configs/image_sim.yaml` 给出指南中的 H200 模板（global batch 512、AdamW、峰值学习率 1e-5、warmup 500 步、总计 5000 步）。本机 8×4090 使用全局 128，每卡 16，每步在整个全局 batch 上计算一次 FD。50,000 张 warm-start 在所有 rank 间合计，使用原 DDT 的一步生成图初始化三个特征的 FP64 一阶和二阶矩。EMA beta 为 0.999。前向为 BF16，矩阵分解为 FP64。完整 batch 的梯度通过 local-slice gather 和 DDP 平均相结合，默认 `ddp_loss_scale=world`。可单独设置 `ddp_loss_scale=1` 复现上游的梯度倍率。

日志 `metrics.jsonl` 记录各 judge 的 raw FD、归一化总损失、梯度范数、裁剪到 [0,1] 的像素分量比例、latent 标准差、学习率、显存及吞吐。warm-start 结束和每 1000 步写入 `last.pt`，其中含 AdamW、调度器、各 rank 的 RNG 和三个 EMA；续训时校验训练配置、world size、参考统计与 decoder 摘要。同期导出 `ddt-step-NNNNNN.pt`，其内容为可被原 RAEv2 strict-load 的原始 DDT state dict。每 500 步保存使用固定 seed 和类别的预览，每 1000 步生成独立的 5000 张样本并报告 fresh FD（无偏样本协方差）。

本机运行 `bash run_local_ig178.sh` 可从原始 DDT 权重启动 IG=1.78 的 5000 步实验，并在结束后生成 50K 张 PNG、计算 FID/IS/FDr6。此实验使用 `configs/ddt-xl-k7-1nfe-ig1.78.yaml`。单独调用下述 `latent`、`fresh` 和 `sample` 时，用 `--config configs/ddt-xl-k7-1nfe-ig1.78.yaml` 搭配对应实验的导出权重。原版 RAEv2 离线采样同样可读取该 YAML。

## 采样与评估

```bash
# 原始多步（100 步、IG=1.78）和原始一步，用同一组噪声和标签绘图
bash run.sh baselines
export CHECKPOINT="$OUTPUT_DIR/ddt-step-005000.pt"
# 只生成 normalized latent，分片中保存全局 id、labels 和 [B,1024,16,16] tensor
SAMPLE_DIR="$OUTPUT_DIR/latents" bash run.sh latent --count 8
# 直接用浮点解码图计算三个 fresh FD
bash run.sh fresh --count 10000
# 独立 50K PNG，每类 50 张；沿用仓库内的离线 FID/IS/FDr6 协议
SAMPLE_DIR="$OUTPUT_DIR/images" bash run.sh sample --count 50000
SAMPLE_DIR="$OUTPUT_DIR/images" bash run.sh metrics
```

下游需要归一化 patch tokens 时，对 `generate_latent(ddt, noise, labels)` 做 `flatten(2).transpose(1,2)`。原 RAEv2 的离线评估也可使用 `configs/ddt-xl-k7-1nfe.yaml`，将 `stage_2.ckpt` 指向导出的纯权重、将 decoder、stats 和 eval dataset 指向集群实际位置，再从 RAEv2 根目录启动 `src/offline_eval.py`。此路径使用官方评估环境和数据集，在线 FD 训练本身只读三组参考统计。

## 参考统计和验证

Inception 对应 FD-Loss 默认的 `guided_diffusion_stats.npz`，SigLIP2 和 MAE 对应各自的 `in256_t224_stats.npz`。三个输出头都读取 `mu/sigma`。本机缓存对应 nanogen stats snapshot `0227134b29f25704c3856ec002ce4a2183cc7419`。本机 `fid_stats/jit_in256_stats.npz` 属于 JiT 的评估配置。需重算特定 judge 时可在相邻 FD-Loss 仓库运行 `compute_repr_stats.py`，数据根目录传 `--data_path /data0/datasets/imagenet`，分辨率、权重和 pooling 与本项目 YAML 对齐，并用单独目录保存新统计。

```bash
python -m pytest -q tests
PYTHONPATH="$PWD" torchrun --standalone --nproc_per_node=8 tests/smoke_nccl.py
```

测试覆盖与官方 Euler 一步输出及 decoder 的对齐、梯度冻结、同 global batch 的单卡/双 rank 梯度一致、FD 断点续训的下一步一致和官方权重导出。8 卡 smoke 使用小模型和临时目录。4090 环境核对版本为 torch 2.7.0、torchvision 0.22.0、timm 1.0.17、transformers 4.56.1、omegaconf 2.3.0。

`fd_vendor` 的 FD、FeatureQueue、表征和可微 Inception 源于 FD-Loss commit `5c03b8112fec8b9432631e4ce053c0d918cc24bc`，保留其 MIT 许可证。模型与配置源于仓库内 RAEv2，许可证见 `LICENSE-RAEv2`。[FD-Loss](https://github.com/Jiawei-Yang/FD-Loss) · [RAEv2](https://github.com/nanovisionx/RAEv2)
