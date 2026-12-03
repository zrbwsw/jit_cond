# 离线 FID、Inception Score 与 FDR6

离线流程先用 `offline_sample.py` 完成分布式采样并保留编号 PNG，再由 `evaluation.evaluate_fdr6` 在单卡上计算 `fid,inception_score,fdr6`。默认不生成额外 NPZ，也不覆盖在线评估结果。

## 本地资源

默认使用项目同级的 `../nanogen-evals`，可用 `NANOGEN_EVALS_ROOT` 或 `--cache-root` 覆盖。六个提取器为 InceptionV3、ConvNeXtV2-B、DINOv2-L、MAE-L、SigLIP-SO400M、CLIP-L，模型及参考统计值均离线加载。FDR6 的归一化常数和计算方式来自 FD-Loss；实现复用 RAEv2 的 `fd_evaluator`。

```bash
PYTHONPATH=. python -m evaluation.evaluate_fdr6 --check-assets
```

离线 FID 的 `imagenet_256_fid_stats.npz` 与在线 JiT 的 `jit_in256_stats.npz` 均值和协方差一致。离线 IS 使用 vendored evaluator 的数值协议，与在线 `torch_fidelity` IS 不完全相同，结果应标明为 offline IS。

## 采样并评估

```bash
bash sh/offline_sample_eval.sh --dry-run
CHECKPOINT=/path/to/checkpoint-80.pth bash sh/offline_sample_eval.sh
```

默认生成 50,000 张 256×256 图像，Pixel 使用 Heun-50、CFG 2.0、interval `[0.1,1]`。`GPU_HOST`、`CFG`、`CFG_BRANCHES_PIXEL`、`NUM_IMAGES`、`GEN_BSZ`、`EVAL_BATCH_SIZE`、`EVAL_DIR` 等均可通过环境变量覆盖。修改 seed、grounding layers 或其他未体现在默认目录名中的配置时，应显式指定新的 `EVAL_DIR`。

输出目录包含：

- `sampling_manifest.json` 和 `image_dir.txt`：checkpoint、采样参数及实际 PNG 目录。
- `sampling.log`、`launcher.log`：采样和启动日志。
- `evaluation_assets.json`：六网络与参考统计值检查结果。
- `offline_metrics.json`、`offline_metrics.log`：FID、offline IS、FDR6 及六个 FDR 分量。

PNG 默认保留，便于复算。只有完整采样后才发布 `image_dir.txt`；指标失败后可重新执行脚本，此时只重算指标。指标 JSON 原子写入，文件锁防止同一目录重复运行。

## 直接评估已有图片

```bash
IMAGES_DIR=/path/to/numbered_pngs NUM_IMAGES=50000 \
EVAL_DIR=/path/to/results bash sh/offline_sample_eval.sh
```

也可以直接调用 Python，支持 PNG/JPEG 目录或包含 `arr_0`/`images` 的 uint8 RGB NHWC NPZ：

```bash
PYTHONPATH=. python -m evaluation.evaluate_fdr6 \
  --images /path/to/numbered_pngs --expected-count 50000 \
  --metrics fid,inception_score,fdr6 \
  --output-json /path/to/offline_metrics.json
```

`patch_gate_gd` 的脚本默认 `GROUNDING_SPLIT=val`，采样使用同类别真实 clean 图像，不加载 RAEv2 DDT。其他目录默认从 RAEv2 DDT-XL 采样 latent。
