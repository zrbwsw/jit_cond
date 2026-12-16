# Table 10 · PixelDiT2-H/16 的 E80 CFG sweep

截至 2026-12-16，六个 E80 断点共完成 19 组离线 50K 评估。**下一轮依次测 `all 1.4`、`allr 1.4`、`47r 1.3`**。三组都只缺当前最低 FID 左侧的一档。若新结果更好，还需要继续向下测。

本轮要回答的问题是，在 REPA 对齐点之前、之后或两侧注入 grounding 时，加入 REPA 如何影响生成质量。每个方法独立选择 Pixel CFG，再按相同的 grounding 位置配对比较。层号从 0 开始，REPA 对齐 block 7 的输出，`final` 表示最终 AdaLN。所有结果都来自 ImageNet 256×256 的固定 E80 快照。

## 1. 从哪里继续

| 代号 | Grounding | REPA | 已测 Pixel CFG | 当前最低 FID | 对应 CFG | 下一步 |
|---|---|---|---|---:|---:|---|
| `all` | 0–31 + final | 无 | 1.5、1.6 | 1.352202 | 1.5 | **测 1.4** |
| `allr` | 0–31 + final | DINOv2-B/14 | 1.5、1.6 | 1.465577 | 1.5 | **测 1.4** |
| `47r` | 4–7 | DINOv2-B/14 | 1.4、1.5、1.6 | 1.534611 | 1.4 | **测 1.3** |
| `47` | 4–7 | 无 | 1.5、1.6、1.7 | 1.385370 | 1.6 | 两侧已测 |
| `1219` | 12–19 | 无 | 1.5、1.6、1.7、1.8、1.9 | 1.360670 | 1.6 | 两侧已测 |
| `1219r` | 12–19 | DINOv2-B/14 | 1.4、1.5、1.6、1.7 | 1.485461 | 1.5 | 两侧已测 |

原机器在 `all 1.4` 生成 21,440 张图片后中断。这些图片只保存在原机器，没有完整指标。**新机器从零生成该档的 50,000 张图片**。另外两档尚未启动。这里只需做离线采样和评估，无需续训。

## 2. 下载三个断点

使用 [代码版本 8b4560c](https://github.com/zrbwsw/jit_cond/commit/8b4560c46494b8fd713e9950e4b2327c466fa9ce) 或包含该版本的主分支。保留整个仓库，采样脚本会引用同级 RAEv2 和 JiT 评估模块。在装有 Hugging Face CLI 的环境中，使用有权访问[私有模型仓库](https://huggingface.co/RuobeiZhang/jit-cond-pixeldit2-h-e80-sweep)的账户下载。

```bash
git clone https://github.com/zrbwsw/jit_cond.git
cd jit_cond/PixelDiTv2_cond_RAEv2_select_layer_patch_gate_ig_pred
hf auth whoami
hf download RuobeiZhang/jit-cond-pixeldit2-h-e80-sweep \
  --include 'checkpoints/*' SHA256SUMS sweep.json comparison.tsv \
  --local-dir .
sha256sum -c SHA256SUMS
```

如未登录，先运行 `hf auth login`。校验应有三个 `OK`。三个断点合计约 44.50 GiB，每档 50K PNG 另需约 7–10 GiB。预训练权重和评估缓存还需单独留出空间。

- [sweep.json](https://huggingface.co/RuobeiZhang/jit-cond-pixeldit2-h-e80-sweep/blob/main/sweep.json) 记录每个断点的相对路径、字节数、SHA-256、层号及下一档 CFG。保持原有的 `checkpoints/<实验名>/checkpoint-80.pth` 结构。`47r` 沿用 `4567-patch-gate-inddrop-e80` 的目录后缀，实际启用了 REPA。
- [comparison.tsv](https://huggingface.co/RuobeiZhang/jit-cond-pixeldit2-h-e80-sweep/blob/main/comparison.tsv) 是交接时的 19 组完整指标。新评估会写入本地断点旁的目录，历史 TSV 保持不变。

## 3. 在 GPU 节点准备环境

以下命令均从上述 PixelDiT2-H 实验目录执行。Python 包版本见[实验 README](PixelDiTv2_cond_RAEv2_select_layer_patch_gate_ig_pred/README.md)。先准备好 [RAEv2 权重](RAEv2/README.md)和[离线评估缓存](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred_repa/evaluation/README.md)，把两个环境变量改为实际的绝对路径。若当前终端已设置 `DINO_STAT_PATH`、`RAEV2_CHECKPOINT`、`RAEV2_CONFIG` 或 `RAEV2_ROOT`，请确认这些覆盖项指向本次实验的资源。

```bash
export RAEV2_MODELS_ROOT=/path/to/pretrain_models/RAEv2
export NANOGEN_EVALS_ROOT=/path/to/nanogen-evals

test -s "$RAEV2_MODELS_ROOT/stage1/imagenet/dinov3l-k7/stats.pt"
test -s "$RAEV2_MODELS_ROOT/stage2/imagenet/dinov3l-k7/checkpoint.pt"
EVALUATOR=../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred_repa
PYTHONPATH="$EVALUATOR" python -m evaluation.evaluate_fdr6 \
  --check-assets --cache-root "$NANOGEN_EVALS_ROOT" --metrics fid,inception_score,fdr6
```

确认六个特征提取器及参考统计可用。采样直接使用 RAEv2 DDT 生成语义特征，评估使用本地缓存。无需 ImageNet 训练集或 RAEv2 decoder。

## 4. 运行下一轮

使用[单机入口](PixelDiTv2_cond_RAEv2_select_layer_patch_gate_ig_pred/sh/sample_e80_remote.py)，在分配到的 8 卡 GPU 节点执行。它沿用调度器分配的 `CUDA_VISIBLE_DEVICES`，无需旧集群的 SSH 别名。下列命令中的 `--dry-run` 仅预览参数。三次正式运行用同一组卡，依次执行。

```bash
python sh/sample_e80_remote.py all 1.4 --dry-run

python sh/sample_e80_remote.py all 1.4
python sh/sample_e80_remote.py allr 1.4
python sh/sample_e80_remote.py 47r 1.3
```

统一使用 seed 0，每卡 batch 16，50,000 张图。RAEv2 使用 Euler-100、CFG 1.0、IG 1.78，IG 区间为 `[0.1,1]`。Pixel 使用 Heun-50、`v_1_1 / v_0_0`，CFG 区间为 `[0.1,1]`。仅改变 Pixel CFG scale。

若任务中断，保留同一目录、权重、8 卡布局和采样参数，重新执行同一条命令。脚本会校验并补采缺失或损坏的图片。若已生成完整的 `image_dir.txt`，则复用对应图片继续评估。待 `offline_metrics.json` 写入并核验后，才将该档记为完成。

## 5. 按结果决定下一步

在实验目录中查看新结果，以下命令只读 JSON。

```bash
python - <<'PY'
import json
from pathlib import Path

for item in json.loads(Path("sweep.json").read_text())["checkpoints"]:
    base = Path(item["path"]).parent
    for report in sorted(base.glob("eval_checkpoint-80_*_raev2_euler100_pixelheun50_image50000/offline_metrics.json")):
        data = json.loads(report.read_text())
        assert data["num_images"] == 50000
        cfg = report.parent.name.split("jitcfg")[1].split("_")[0]
        scores = data["metrics"]
        print(item["key"], cfg, scores["fid"], scores["inception_score"], scores["fdr6"])
PY
```

按 `key` 和 `cfg` 两列将新结果与下载的 `comparison.tsv` 合并。按**未舍入的 FID** 选择实测最低点。全层无 REPA 的 CFG 1.5 和 1.6 分别为 1.352201858 和 1.352411725，保留三位小数后均显示 1.352。

1. 若最低点左右各 0.1 都已测完，该断点本轮结束。只补缺失的邻点，搜索范围为 1.0–2.0。到达边界时注明边界最优。
2. 例如 `all 1.4` 若优于 1.5，继续执行 `python sh/sample_e80_remote.py all 1.3`。若 1.5 仍最低，则 1.4 和 1.6 已齐，停止该组。对 `47r` 同理，若 1.3 进一步改善则测 1.2。
3. 每组保留最低点及两侧的 FID、离线 IS 和 FDR6。分别比较同一 grounding 位置下有无 REPA 的最佳配置。半步数采样和其他 epoch 的在线结果单独记录。
