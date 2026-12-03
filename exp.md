# PixelCond 实验结果与表格说明

更新于 2026-12-03。本文按顺序对应 [exp1113.tex](exp1113.tex) 的 **Table 1–19**，记录已经由日志确认的实验结果。FID 和 FDR6 越低越好，IS 越高越好；除特别说明外，指标均来自 50,000 张生成图片。

空白项表示尚未形成有效的对应指标，不用训练中的估计值代替。不同表的语义 encoder、条件构造、训练轮数、采样器和 CFG 不完全相同，比较时必须先核对这些设置。

## 最新结果摘要

- **四层 patch-gate + IG-pred**：E80、Pixel CFG 2.0 的在线结果为 **FID 2.1943、IS 238.3955**，是当前 JiT-B 系列最低在线 FID；同一 checkpoint 的离线 fd-evaluator 结果为 **FID 2.17、IS 240.2、FDR6 6.47**。grounding-only 为 2.2491 / 237.8359，此前 patch-gate 为 2.2342 / 236.7551，independent drop 为 2.2780 / 236.4937，全层 uniform pred 为 2.3556 / 237.9241。
- **Ground-truth clean-image grounding（GD）**：在线 CFG 2.0 在 E80 为 FID 30.1439，说明沿用 pred 实验的强 CFG 会产生过引导；离线改为 CFG 1.5 后达到 **FID 2.8029、IS 210.2633**，优于 CFG 1.0 的 3.1647 和 CFG 1.6 的 2.8384。
- **IG-pred + REPA**：E80 为 **FID 3.7725、IS 216.2604**，弱于同设置不加 REPA 的 2.1943 / 238.3955，说明当前 REPA block 8、权重 0.5 的配置没有带来收益。
- **RAEv2 预训练 NFE 对照**：E0（Euler-100、CFG 1、IG 1.78）复现为 **FID 1.02、IS 260.3、FDR6 2.13**；未 post-train 的 E1（单次 `t=1` x-prediction、CFG/IG 1）为 **FID 283.84、IS 1.5、FDR6 259.98**，确认初始一步生成与多步生成差距显著。
- **uniform pred（`U[0.75,1)`）**：E80、CFG 2.9 为 **2.9183 / 232.5809**，CFG 2.0 为 **2.3556 / 237.9241**。
- **fixed pred（`t_dino_pixel=0.75`）**：E80、CFG 2.9 为 **3.4441 / 228.3252**，CFG 2.0 为 **2.5530 / 235.1281**。
- **cached latent 推理消融**：同一 clean cache 下，`U[0.75,1)` 加噪为 **3.2575 / 224.8678**，固定 0.75 加噪为 **14.2003 / 152.7864**；不加噪基线为 2.3556 / 237.9241。clean cache 的 `v_1_1/v_1_0` 为 **4.1269 / 219.0288**，`v_1_1/v_0_1` 为 **2.4293 / 230.3000**。
- **`U[0.5,1)` pred**：E80、CFG 2.9 为 **2.9443 / 232.6001**，CFG 2.0 为 **2.3511 / 238.2309**。
- **PixelDiT2-H keep-grounding**：E60 为 **FID 1.8161、IS 240.4313**，E80 为 **FID 1.7331、IS 242.2704**，明显优于此前默认 skip-grounding 的 E60 FID 5.52，说明训练与采样 unconditional 分支一致化的重要性。

## Table 1：语义内容与 AdaLN 注入方式

Table 1 是早期 JiT-B/16 条件分支对照，核心变量是语义内容和注入方式：

- 原始 JiT 基线：E80、CFG 5.1 时 FID 6.77；E600 时 FID 3.66。
- clean patch + Patch-level AdaLN：E101、使用真实参考图时为 FID 3.58，属于 oracle/reference conditioning，不是自由生成结果。
- class-level grounding：每类共享一张验证图，E101 为 FID 28.26，明显差于实例级参考。
- clean CLS + Block-level AdaLN：E80 为 FID 6.53。
- noisy image → frozen DINO → projector：E80 为 FID 14.31，采样时每个轨迹状态都需重新提取条件。

这些结果说明语义的空间粒度、参考图信息和注入方式都会影响生成，但不能把差距只归因于 AdaLN 的名称。

## Table 2：DinoDiT noised / 联合与两阶段 Pixel JiT

Table 2 使用 DINOv3-B/16 patch latent，主体条件为：

`c = t_pixel + y + t_dino_pixel + W_g z_cond`。

主要结果：

- 联合训练 E80：JiT CFG 2.9 时 FID 5.35，CFG 2.3 时 5.21。
- 冻结 DinoDiT E160 → Pixel E80：CFG 2.9 时 FID 5.28。
- 同组 Pixel E160：CFG 2.9 时 FID 5.13；DINO CFG 1.8、JiT CFG 2.1 时 FID 4.76。
- clean-val reference：FID 3.45；clean-train reference：FID 2.28。它们是使用真实图像语义的参考结果，与 DinoDiT 自由采样条件不是同一种推理设置。
- noised clean-train：随机 `t_dino_pixel` 时 FID 2.36，固定 0.75 时为 2.49。

该表用于衡量 DinoDiT 条件误差以及真实语义参考与自由生成之间的差距。

## Table 3：冻结 DinoDiT 的单步 pred 条件

Table 3 在训练时先对 clean latent 加噪，再由冻结 DinoDiT 做一次单步预测，Pixel 使用预测后的 tokens 和 `t_dino=1`。Inference 仍由冻结 DinoDiT 完成多步语义采样，再执行 Pixel sampling。

- DinoDiT E80 → Pixel E80：JiT CFG 2.9 时 FID 5.58，CFG 2.3 时 5.18。
- DinoDiT E160 → Pixel E80：CFG 2.9 时 FID 5.43。
- DinoDiT E160 → Pixel E160：CFG 2.9 时 FID 5.25；DINO CFG 1.8、JiT CFG 2.1 时 FID 4.62；DINO Heun-50 后进一步达到 FID 4.32。
- clean-val reference：FID 4.85；clean-train reference：FID 3.52。
- pred clean-train：随机 corruption time 时 FID 2.51，固定 0.75 时为 2.39。

Table 3 与 Table 2 的关键区别是：这里训练注入的是 DinoDiT 的单步预测，而 Table 2 的 noised 主体直接使用加噪 latent。

## Table 4：RAEv2 clean latent + JiT-B/16

Table 4 使用 RAEv2 normalized DINOv3-L k=7 clean patch tokens。Inference 改由冻结的 RAEv2 DDT-XL EMA 采样 normalized latent，再执行 Pixel Heun-50。

| Pixel epoch | 采样设置 | FID | IS |
| --- | --- | ---: | ---: |
| 40 | JiT CFG 2.9 | 4.54 | 224.2 |
| 60 | JiT CFG 2.9 | 3.98 | 230.0 |
| 80 | JiT CFG 2.9 | 3.88 | 231.7 |
| 80 | JiT CFG 2.0 | 3.50 | 231.9 |
| 160 | JiT CFG 2.0 | 3.38 | 232.1 |
| 240 | JiT CFG 2.0 | **3.28** | **233.8** |

该组是后续 RAEv2 noised、pred 以及 PixelDiT2-H 的 clean-B 对照。E60 的 3.98 / 230.0 也用于默认 skip-grounding H 的同 epoch 比较。

## Table 5：RAEv2 noised latent + JiT-B/16（无 DINO time embedding）

Training 使用：

`z_cond = t_dino_pixel * clean + (1 - t_dino_pixel) * noise`，其中 `t_dino_pixel ~ U[0.75,1)`。

Pixel 只接收 `E_pixel(t_pixel) + E_y(y) + W_g(z_cond)`，不额外接收 `t_dino_pixel` embedding。Inference 使用完整 RAEv2 sampler 生成的 latent。

| Pixel epoch | 采样设置 | FID | IS |
| --- | --- | ---: | ---: |
| 20 | JiT CFG 2.9 | 14.91 | 147.2 |
| 40 | JiT CFG 2.9 | 4.39 | 223.9 |
| 60 | JiT CFG 2.9 | 3.78 | 229.9 |
| 80 | JiT CFG 2.9 | 3.64 | 232.7 |
| 80 | JiT CFG 2.0 | **3.23** | **233.6** |

更精确的 E80、CFG 2.0 日志值为 FID 3.2272、IS 233.6044。有效采样明确使用 `condition_mode_pixel=noised`；此前误用 clean 模式的失败采样不计入结果。

## Table 6：RAEv2 DDT 单步 pred + JiT-B/16（无 DINO time embedding）

Training 先按 Table 5 的方式构造 noised latent，再由冻结的 RAEv2 DDT-XL 做一次 clean x-prediction。RAEv2 的时间方向为 `x_t=(1-t)*clean+t*noise`，因此 DDT 接收 `t_rae=1-t_dino_pixel`。Pixel 只接收预测 tokens，不接收额外 DINO 时间 embedding。

| Pixel epoch | 采样设置 | FID | IS |
| --- | --- | ---: | ---: |
| 20 | JiT CFG 2.9 | 15.71 | 152.1 |
| 40 | JiT CFG 2.9 | 4.25 | 223.6 |
| 60 | JiT CFG 2.9 | 3.71 | 230.8 |
| 80 | JiT CFG 2.9 | 3.54 | 232.8 |
| 80 | JiT CFG 2.0 | **2.95** | **237.0** |

更精确的 E80、CFG 2.0 日志值为 FID 2.9548、IS 237.0268。该结果优于同模型 noised 的 3.2272 / 233.6044，比较时仍需同时保留两边的训练轮数和采样设置。

## Table 7：uniform pred + JiT-B/16（`t_dino_pixel ~ U[0.75,1)`）

该组使用 `stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_e80.sh` 对应的命名实验。Stage 1 只加载 frozen RAEv2 DDT-XL，不训练；Stage 2 为 Pixel-space JiT-B/16。训练 corruption 时间为 `U[0.75,1)`，但不向 Pixel 注入额外 DINO time embedding。

| Pixel epoch | 采样设置 | FID | IS |
| --- | --- | ---: | ---: |
| 20 | JiT CFG 2.9 | 12.44 | 165.8 |
| 40 | JiT CFG 2.9 | 3.34 | 225.3 |
| 60 | JiT CFG 2.9 | 3.10 | 228.8 |
| 80 | JiT CFG 2.9 | 2.92 | 232.6 |
| 80 | JiT CFG 2.0 | **2.36** | **237.9** |

E80 更精确的日志值为：CFG 2.9 时 FID 2.9183、IS 232.5809；CFG 2.0 时 FID 2.3556、IS 237.9241。

同一 checkpoint 还使用 50,000 个逐样本保存的 RAEv2 cached latents 做了推理消融。所有行均使用 JiT CFG 2.0、interval `[0.1,1]`；默认 CFG 分支为 `v_1_1/v_0_0`：

| Cached grounding / CFG 分支 | FID | IS |
| --- | ---: | ---: |
| clean latent，默认 `v_1_1/v_0_0` | **2.36** | **237.9** |
| latent 加噪，`t ~ U[0.75,1)` | 3.26 | 224.9 |
| latent 加噪，固定 `t=0.75` | 14.20 | 152.8 |
| clean latent，改为 `v_1_1/v_1_0` | 4.13 | 219.0 |
| clean latent，改为 `v_1_1/v_0_1` | 2.43 | 230.3 |

对应精确值依次为 2.3556 / 237.9241、3.2575 / 224.8678、14.2003 / 152.7864、4.1269 / 219.0288 和 2.4293 / 230.3000。RAEv2 sampler 与目录命名均为 **Euler 100**；Pixel 仍为 Heun 50。

## Table 8：fixed pred + JiT-B/16（`t_dino_pixel=0.75`）

该组使用 `stage1_dinov3l_k7_raev2_stage2_jitb_0.75_pred_e80.sh` 对应的命名实验。训练时固定 `t_dino_pixel=0.75`，即每个 latent 都按 75% clean + 25% noise 插值；该时间只用于 corruption 和 DDT 调用，不进入 Pixel condition。

| Pixel epoch | 采样设置 | FID | IS |
| --- | --- | ---: | ---: |
| 20 | JiT CFG 2.9 | 14.92 | 148.5 |
| 40 | JiT CFG 2.9 | 3.89 | 220.0 |
| 60 | JiT CFG 2.9 | 3.51 | 226.8 |
| 80 | JiT CFG 2.9 | 3.44 | 228.3 |
| 80 | JiT CFG 2.0 | **2.55** | **235.1** |

E80 更精确的日志值为：CFG 2.9 时 FID 3.4441、IS 228.3252；CFG 2.0 时 FID 2.5530、IS 235.1281。固定 corruption time 的训练在 CFG 2.0 下优于 CFG 2.9，但仍弱于 Table 7 的 uniform pred。

## Table 9：pred + JiT-B/16（`t_dino_pixel ~ U[0.5,1)`）

该组扩大训练时的 corruption 区间，clean latent 权重从 `U[0.5,1)` 采样，即噪声权重为 `(0,0.5]`。DDT 预测和 Pixel condition 形式与 Table 7 相同。

| Pixel epoch | 采样设置 | FID | IS |
| --- | --- | ---: | ---: |
| 20 | JiT CFG 2.9 | 15.06 | 148.5 |
| 40 | JiT CFG 2.9 | 3.40 | 224.8 |
| 60 | JiT CFG 2.9 | 3.14 | 229.1 |
| 80 | JiT CFG 2.9 | 2.94 | 232.6 |
| 80 | JiT CFG 2.0 | **2.35** | **238.2** |

E80 更精确的日志值为：CFG 2.9 时 FID 2.9443、IS 232.6001；CFG 2.0 时 FID 2.3511、IS 238.2309。

## Table 10：只在中间四层注入 patch AdaLN

该组在 JiT-B/16 的 blocks `4、5、6、7`（从 0 开始，即第 5–8 个 block）对 image patch 使用 `E_t(t)+E_y(y)+W_g(g_i)`。其他 block、类别前缀 token 和 Final Layer 只使用全局 `t+y`；选中层写入残差流的语义特征仍会传播到后续层。训练仍为 `U[0.75,1)` pred、80 epoch。

| Pixel epoch | 采样设置 | FID | IS |
| --- | --- | ---: | ---: |
| 20 | JiT CFG 2.9 | 15.32 | 155.3 |
| 40 | JiT CFG 2.9 | 3.22 | 226.5 |
| 60 | JiT CFG 2.9 | 2.85 | 231.3 |
| 80 | JiT CFG 2.9 | 2.75 | 233.4 |
| 80 | JiT CFG 2.0 | **2.31** | **237.1** |

E80、CFG 2.0 的精确日志值为 **FID 2.3116、IS 237.0982**。与 Table 7 全层注入的 2.3556 / 237.9241 相比，中间四层的 FID 略低、IS 略低，差异应结合两项指标和后续重复实验判断。

## Table 11：中间四层 patch AdaLN + independent label/grounding drop

该组仍在 blocks `4、5、6、7` 注入 patch AdaLN，但 label 与 grounding 分别使用独立随机数进行 dropout，概率均为 `p=0.1`。因此一个 batch 内可以同时出现保留/丢弃类别和保留/丢弃 grounding 的四种组合，而不是只出现 `v_1_1` 与 `v_0_0`。训练使用 `U[0.75,1)` pred，在线采样为 CFG 2.0、interval `[0.1,1]`。

| Pixel epoch | FID | IS |
| --- | ---: | ---: |
| 20 | 16.49 | 143.1 |
| 40 | 3.15 | 224.2 |
| 60 | 2.38 | 235.8 |
| 80 | **2.28** | **236.5** |

对应精确日志值为 16.4865 / 143.1103、3.1547 / 224.2212、2.3795 / 235.7829 和 **2.2780 / 236.4937**。E80 相比 Table 10 的 2.3116 / 237.0982 略有改善，但 IS 也略有下降。

## Table 12：四层 pooled-patch gate + independent drop

该组在 Table 11 的独立 dropout 基础上加入 pooled-patch gates。每个选中 block 对当前图像 patch 求均值，通过两层 MLP 和 sigmoid 得到逐样本标量系数，仅缩放该样本的 grounding 项；它不是逐 patch 的独立 gate。四个 gate 位于 blocks `4、5、6、7`，训练和在线采样设置与 Table 11 相同。

| Pixel epoch | FID | IS |
| --- | ---: | ---: |
| 20 | 15.39 | 146.3 |
| 40 | 3.26 | 223.9 |
| 60 | 2.42 | 235.8 |
| 80 | **2.23** | **236.8** |

对应精确日志值为 15.3863 / 146.3216、3.2645 / 223.8751、2.4199 / 235.8438 和 **2.2342 / 236.7551**。这是引入 IG-pred 前的最佳结果；与无 gate 的 independent drop 相比，E80 的 FID 更低、IS 更高。

## Table 13：四层 patch-gate + grounding-only Pixel CFG

该组让 Pixel 只建模 `p(x|g)`，主干不再使用类别 embedding，也不使用由类别条件化的 context tokens。代码仍保留 32 个可学习 in-context 向量，但它们不由 `y` 生成。选中层的条件为 `c_l,i = E_t(t) + a_l * Proj(g_i)`；其他层和 Final Layer 仅使用 `E_t(t)`，均不包含 `y`。训练和采样使用 `v_0_1 / v_0_0`，`grounding_drop_p=0.1`，其余仍是四层 pooled-patch gates、`U[0.75,1)` pred 和在线 CFG 2.0。类别仅用于 RAEv2 DDT-XL 的语义采样。

| Pixel epoch | FID | IS |
| --- | ---: | ---: |
| 20 | 15.92 | 146.9 |
| 40 | 3.27 | 224.4 |
| 60 | 2.51 | 233.1 |
| 80 | **2.25** | **237.8** |

对应精确日志值为 15.9187 / 146.9079、3.2735 / 224.4088、2.5092 / 233.1397 和 **2.2491 / 237.8359**。与 Table 12 的 2.2342 / 236.7551 相比，grounding-only 的 FID 略高，但 IS 更高。

## Table 14：四层 patch-gate + IG-pred

该组在 Table 12 的最佳配置上，将训练时的单步 clean prediction 改为 interval-guided prediction。冻结 DDT 同时给出 full 和 base clean latent 预测，在 RAEv2 时间 `r=1-t_dino_pixel` 属于 `[0.1,1]` 时使用 `base + 1.78 × (full-base)`，其余样本使用 full。独立 label/grounding dropout、四层 pooled-patch gates、pred `U[0.75,1)` 和在线 CFG 2.0 均保持不变。

| Pixel epoch | FID | IS |
| --- | ---: | ---: |
| 20 | 15.17 | 147.7 |
| 40 | 3.18 | 226.3 |
| 60 | 2.36 | 237.5 |
| 80 | **2.19** | **238.4** |

对应精确在线日志值为 15.1731 / 147.6920、3.1788 / 226.2645、2.3563 / 237.5120 和 **2.1943 / 238.3955**。这是当前 JiT-B 系列最低在线 FID，同时具有最高的在线 IS，说明 interval-guided 的训练条件预测在这组设置下有效。

同一 E80 checkpoint 还使用离线 fd-evaluator 重新评估 50K 图片，得到 **FID 2.17、IS 240.2、FDR6 6.47**。这里的 offline IS 与训练期间 `torch_fidelity` 的 online IS 数值协议不同，不能把两种 IS 当作完全相同的实现直接比较。

## Table 15：Ground-truth clean-image grounding（GD）

该组使用真实 clean image 的 RAEv2-normalized DINOv3-L k=7 patch tokens，训练和评估都绕过 DDT sampling，`t_dino_pixel=1`。Pixel JiT-B/16 保留 blocks `4、5、6、7` 的 pooled-patch gates 和独立 label/grounding dropout（均为 0.1）；评估 grounding 来自 ImageNet validation images。

在线采样沿用 pred 系列的 CFG 2.0、interval `[0.1,1]`：

| Pixel epoch | loss_jit | FID | IS |
| --- | ---: | ---: | ---: |
| 20 | 0.0390 | 15.73 | 133.9 |
| 40 | 0.0362 | 30.06 | 192.5 |
| 60 | 0.0352 | 29.98 | 195.2 |
| 80 | 0.0345 | 30.14 | 196.5 |

训练 loss 下降但 FID 恶化，说明 ground-truth grounding 不能直接复用 pred 模型的强 CFG。对同一 E80 checkpoint 进行离线 50K 采样后：

| Pixel CFG；interval | FID | IS |
| --- | ---: | ---: |
| 1.0；`[0.1,1]` | 3.1647 | 202.3996 |
| 1.5；`[0.1,1]` | **2.8029** | **210.2633** |
| 1.6；`[0.1,1]` | 2.8384 | 210.4426 |

CFG 1.5 是三组已测设置中的最佳值。该表是真实图像条件参考，不等同于由语义模型自由采样 grounding 的生成结果。

## Table 16：四层 patch-gate + IG-pred + REPA

该组在 Table 14 的 IG-pred、四层 pooled-patch gates 和独立 dropout 配置上加入 DINOv2-B/14 REPA。REPA 对齐 **block 8 的输出**，训练目标为 `L = L_jit + 0.5 * L_cos`，Pixel 在线采样仍为 CFG 2.0、interval `[0.1,1]`。

| Pixel epoch | loss_jit | cos_loss | FID | IS |
| --- | ---: | ---: | ---: | ---: |
| 20 | 0.0475 | 0.1777 | 20.89 | 135.2 |
| 40 | 0.0448 | 0.1619 | 5.25 | 206.0 |
| 60 | 0.0437 | 0.1552 | 4.08 | 215.6 |
| 80 | 0.0431 | 0.1507 | **3.77** | **216.3** |

E80 精确日志值为 **FID 3.7725、IS 216.2604**。与 Table 14 不加 REPA 的 2.1943 / 238.3955 相比，当前 block 8、权重 0.5 的 REPA 配置明显更差，不能将 REPA 视为该设置下的有效改进。

## Table 17：RAEv2 clean latent + PixelDiT2-H/16 + REPA

该组保留 PixelDiT2-H 主干和 REPA，损失为 `L = L_fm + 0.5 * L_cos`。Pixel sampling 使用 Heun-50、CFG 2.4、interval `[0.125,0.9]`。

默认 skip-grounding 的结果为：

| Pixel epoch | fm loss | cos loss | FID | IS |
| --- | ---: | ---: | ---: | ---: |
| 20 | 0.0293 | 0.0960 | 10.61 | 162.4 |
| 40 | 0.0269 | 0.0751 | 6.94 | 183.6 |
| 60 | 0.0260 | 0.0677 | 5.52 | 197.3 |

默认 E60 的 H 差于同 epoch clean-B 的 3.98 / 230.0 和 noised-B 的 3.78 / 229.9，但这只是 skip-grounding 分支的表现。

使用 `v_1_1/v_0_1` CFG 分支后，参考分支改为与训练 drop 一致的 `t + y(null) + W_g z_cond`：

| Checkpoint epoch | FID | IS |
| --- | ---: | ---: |
| 60 | **1.82** | **240.4** |
| 80 | **1.73** | **242.3** |

更精确的日志值为 E60 FID 1.8161、IS 240.4313，E80 FID 1.7331、IS 242.2704。该结果说明 H 的主要问题至少包含明显的 training-inference 条件不一致，而不能仅归因于模型规模或 RAEv2 grounding 本身。

## Table 18：预训练 RAEv2 DDT-XL 的多步与初始 1-NFE 对照

该表使用发布的 RAEv2 DDT-XL 预训练权重和官方 RAE decoder，在 ImageNet 256×256 上生成 50,000 张图片，并统一使用离线 fd-evaluator 计算 FID、IS 和 FDR6。

| 方法 | 采样设置 | FID | IS | FDR6 |
| --- | --- | ---: | ---: | ---: |
| E0 | 官方 Euler-100；CFG 1.0、IG 1.78 | **1.02** | **260.3** | **2.13** |
| E1 | 单次 `t=1` x-prediction；CFG 1.0、IG 1.0 | 283.84 | 1.5 | 259.98 |

E0 是预训练多步生成复现结果；E1 是未经过 FD post-train 的初始一步生成结果。E1 与 E3 post-train 的初始化一致：full head、单次前向、CFG/IG 1。两者确认初始一步生成与多步生成存在显著差距，为后续评估 post-train 提供基线。

## Table 19：Cached reconstruction Pixel JiT

Table 19 使用离线 25-step Heun-reconstructed DINO patch tokens 作为 cached conditions：

- E_D=80、E_P=80、JiT CFG 2.9：FID 5.59、IS 259.8。
- 同 checkpoint、JiT CFG 2.1：FID 5.43、IS 260.6。

该组用于评估缓存重建语义的有效性，与 RAEv2 系列使用的 latent space 和采样路径不同，不与 Table 4–18 直接混排排名。

## 表格阅读与代码结构约定

- `E_D`、`E_P` 分别表示语义模型和 Pixel 模型的训练轮数；只有单一 Pixel 训练阶段时重点看 `E_P`。
- 同一 checkpoint 的多组 CFG 结果不能当作不同训练模型；表格中的最佳值也必须同时保留 CFG 和 interval。
- clean-val / clean-train reference 使用真实图片语义，不能与自由生成行直接视为相同任务。
- `noised` 是直接注入加噪 latent；`pred` 是注入冻结语义模型的一步预测；两者 Inference 都使用完整语义采样结果。
- `_no_tdinopixel` 表示不注入额外的 DINO 时间 embedding，并不表示取消 noised/pred 所需的 corruption time。
- `U[0.5,1)` pred、select-layer 和 clean-cache `v_1_1/v_0_1` 的 CFG 2.0 均已有独立有效采样。
- RAEv2 当前采样实现为 Euler 100；缓存和评估目录统一使用 `euler100`。
- `.tex` 在 Table 1–19 之后还保留 B/L comparison 和 related work 两张参考附表；它们不计入本文整理的实验表，也未在本次更新中删除。

当前代码结构：

- Follow 源码：[JiT](JiT)、[RAEv2](RAEv2)、[PixelDiT](PixelDiT)。
- JiT-B/16 ablation：[jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01)。
- 中间层注入 ablation：[jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer)。
- 四层 pooled-patch gate 与独立 dropout：[jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate)。
- Grounding-only Pixel CFG：[jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_grounding_only](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_grounding_only)。
- Interval-guided prediction：[jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred)。
- PixelDiT2-H scale 实验：[PixelDiTv2_cond_RAEv2](PixelDiTv2_cond_RAEv2)。
- Ground-truth clean-image grounding：[jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_gd](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_gd)。
- IG-pred + REPA：[jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred_repa](jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred_repa)。
- RAEv2 一步 latent FD post-train：[RAEv2_FD_posttrain](RAEv2_FD_posttrain)。

GitHub 保留上述源码、当前实验目录及 `exp1113.tex` / `exp.md`。实验目录上传代码、脚本和日志，不上传 checkpoint、TensorBoard event、latent cache、NPZ 或采样图片。
