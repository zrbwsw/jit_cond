# JiT-B 与 PixelDiT2-H 的 IG-pred / REPA 实现核对

**结论（2026-12-05）：Table 8 的 B 是 JiT-B/16；Table 10 的 H 是 PixelDiT2-H/16。两边的 IG-pred、独立丢弃类别与 grounding、DINOv2 REPA 的目标和读层编号都对得上。没有找到时间取反、mask 反用、REPA 取错层或把 context token 算进 cosine loss 的证据。** 但“第 8 个 block 的输出”在 B 上已经过带类别前缀的注意力，在 H 上还没插入前缀。两边的 grounding 投影初始化也不同。这些是实际计算差异；单凭现有实验还不能把指标差异归因给其中某一项。

## 先按相同口径读结果

以下只取 [当前实验表](../exp1113.tex) 和对应训练日志的 **在线 50K、Pixel CFG 2.0** 结果。表内数字为 FID ↓ / IS ↑。Table 8 的离线 CFG 1.5 行使用另一评估协议，不参与比较。

| Backbone | Grounding 层（零基，含端点） | REPA teacher | E20 FID / IS | E80 FID / IS |
|---|---|---|---:|---:|
| JiT-B | 4–7 | 无 | 15.17 / 147.7 | **2.19 / 238.4** |
| JiT-B | 4–7 | DINOv2-B/14 | 20.89 / 135.2 | 3.77 / 216.3 |
| JiT-B | 4–7 | DINOv3-L/16 末层 | 24.02 / 115.1 | 3.70 / 218.1 |
| PixelDiT2-H | 4–7 | 无 | 7.15 / **203.0** | — |
| PixelDiT2-H | 4–7 | DINOv2-B/14 | **6.79** / 190.9 | — |
| PixelDiT2-H | 12–19 | 无 | 8.23 / 184.6 | — |

- **同一 teacher、同一 E20、同一组 gate：** B 加 DINOv2 REPA 后 FID 增加 5.72、IS 降低 12.5；H 的 FID 降低 0.36、IS 也降低约 12.0。两边真正反向的是 **FID**；IS 都偏向无 REPA。FM loss 在两边也都是加 REPA 后更高（B：0.0419 → 0.0475；H：0.0352 → 0.0383）。
- B 的无 REPA 优势在 E40、E60、E80 都可见。H 目前只有共同的 E20 点、一个 seed；0.36 的 FID 差值不足以说明最终排序或统计显著性。
- H 的两个无 REPA 组可以比较 **4–7 四层方案** 与 **12–19 八层方案**。后者同时改变了位置、gate 数量、参数量和是否已有 context，不能从这两行单独估计“层数”或“位置”的作用。H 没有 12–19 + REPA 的对应行。

## 两次移植实际保留了什么

B 在 [实验 JiT 模型](../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred/model_jit.py) 上扩展了 [原 JiT](../JiT/model_jit.py) 的 block 条件输入。H 从 [原 PixelDiT2](../PixelDiT/pixdit_core/pixeldit2_c2i.py) 的图像主干出发，把原来从当前噪声图像取特征、经带时间条件的 projection 生成 grounding 的路径，换成冻结 RAEv2 的外部 patch tokens。原版的 grounding 可进入所有 patch blocks、context 条件和 final layer；这次移植明确限定为选中层的 image-patch AdaLN。对比 [原 grounding](../PixelDiT/pixdit_core/grounding.py)、[实验 H 主干](pixeldit2_c2i.py) 和 [原 H/16 配置](../PixelDiT/c2i/configs/pixeldit2_h16_in256.yaml)。

### 三种 /16 骨干并排比较

前两列对比 JiT 从 B 放大到 H；后两列固定 32 层、1280 宽、16 heads，比较 JiT 和 PixelDiT2 的实现。输入统一为 256×256 RGB，共 256 个图像 patch。JiT-H 列来自构造函数；涉及 grounding 或 REPA 时，按同一套 JiT 实验代码接入 4–7 gate、在索引 7 后读特征来比较。Table 8、10 没有 JiT-H 实测行。

| 核对项 | JiT-B/16（Table 8） | JiT-H/16（源码参照） | PixelDiT2-H/16（Table 10） |
|---|---|---|---|
| 层数 / 宽度 / heads / 每头维度 | 12 / 768 / 12 / 64 | 32 / 1280 / 16 / 80 | 32 / 1280 / 16 / 80 |
| 可训练参数（同口径：Pixel 主干含 grounding 投影和 4–7 gate，无 REPA） | 134,276,356 | 960,390,212 | 960,466,692 |
| RGB patch 输入投影 | 两层卷积，768 → **128** → 768 | 两层卷积，768 → **256** → 1280 | `unfold` + 单个 Linear，**768 → 1280** |
| Pixel 时间嵌入（均为 256 维 sin/cos + MLP） | `max_period=10000` | `max_period=10000` | `max_period=10` |
| 图像位置编码 | 固定二维 sin/cos + Q/K RoPE，坐标 0…15 | 固定二维 sin/cos + Q/K RoPE，坐标 0…15 | 仅 Q/K RoPE，16 个坐标覆盖 0…16 |
| Attention | QKV 有 bias；显式 QK、softmax | QKV 有 bias；显式 QK、softmax | QKV 无 bias；PyTorch SDPA |
| SwiGLU FFN | 两路输入投影打包，线性层有 bias | 两路输入投影打包，线性层有 bias | 两路输入投影独立，线性层无 bias |
| 合成条件到 AdaLN 调制参数 | SiLU → Linear | SiLU → Linear | SiLU → SiLU → Linear（H 配置 `single_silu_cond=False`） |
| 32 个类别 context token 在哪个 block **之前**插入（零基） | **4**（第 5 层） | **10**（第 11 层） | **8**（第 9 层） |
| 索引 4–7 的 grounding blocks 是否看到 context | 四层都看到 | 四层都没看到 | 四层都没看到；12–19 方案的八层都看到 |
| REPA 读第 8 层输出时的序列 | 深度 8/12；288 tokens，去掉前 32 个再对齐 | 深度 8/32；256 tokens，尚无前缀 | 深度 8/32；256 tokens，尚无前缀 |
| 实验新增的 grounding 投影 / gate 初始化 | 1024 → 768，投影置零；gate 用 Xavier | 1024 → 1280，投影置零；gate 用 Xavier | 1024 → 1280，投影与 gate 均用 Linear 默认初始化 |

同为 H 时，context 插入点相差两个 block。**在索引 7 读 REPA，两种 H 都还没有 context，因此这个差别不能用来区分它们在该读点的前缀状态。** 从索引 8 开始，两种 H 才出现“一边有前缀、另一边还没有”的差别。三种骨干都保留 RMSNorm、Q/K norm、六路 AdaLN 和 gated residual；RGB 预测前均移除前缀。[JiT 构造函数](../JiT/model_jit.py) · [PixelDiT2 原 block](../PixelDiT/pixdit_core/modules.py) · [本实验 PixelDiT2 block](modules.py)

**与 REPA 最相关的是相对深度和 context。** 公式都读索引 7 的 **post-block** 输出。B 已经过 8/12 层，此时有 32 个前缀，截取 `[:,32:,:]` 后的 256 个 image tokens 已可通过 self-attention 与类别前缀交互。H 只经过 8/32 层，这时本来就只有 256 个 image tokens；它们仍有类别 AdaLN 条件。对于 4–7，两个模型都在最后一个 grounding block 后取特征，但被监督的表示以及后面剩余的网络不同。读层与去前缀逻辑可对照 [B 的 REPA forward](../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred_repa/model_jit.py)、[H 的 forward](pixeldit2_c2i.py) 和 [PixelDiT2 原版 hook / strip](../PixelDiT/c2i/src/grounded_diffusion.py)。

## 从数据到 loss：哪些逻辑确实一致

1. **Grounding 与 IG-pred。** 同一张 clean RGB 从 `[-1,1]` 转到 `[0,1]`、做 ImageNet 标准化。冻结 DINOv3-L 对索引 11、13、15、17、19、21、23 的 patch features 求层均值，再加末层 patch 的空间均值，用同一份 RAEv2 mean/var 标准化为 `[B,1024,16,16]`。每个样本独立取 `s=t_dino_pixel ~ U[0.75,1)`，`z_s=s*z+(1-s)*noise`。DDT 在 `r=1-s` 用**原始类别**做一次前向，得到 full、base 两个预测；在 `0.1 ≤ r ≤ 1` 时取 `base + 1.78*(full-base)`，区间外取 full。这使约 60% 的训练样本使用引导组合。两头来自同一次调用；base 不是 Pixel 的无条件分支。展平成 `[B,256,1024]` 后才传给 Pixel。[B 的条件构造](../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred/denoiser.py) · [B 的预测](../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred/raev2_latent_sampler.py) · [H 的预测](raev2_latent_sampler.py) · [H 的 k=7 编码](stage1/dinov3_k7_encoder.py)
2. **独立 dropout 与 gate。** 在 DDT 预测完成后才为 Pixel 各抽一次 Bernoulli(0.1)。丢类别就用 null 类别 1000；丢 grounding 就将**投影后的**语义项清零，包括投影 bias。B 的 `grounding_mask=~grounding_drop` 表示保留，H 的 `skip_grounding_mask=grounding_drop` 表示跳过，语义相同。`(y,g)=(1,1)/(1,0)/(0,1)/(0,0)` 的理论占比分别为 81% / 9% / 9% / 1%。每个选中 block 对输入 **image tokens** 求均值，经独立 MLP + sigmoid，给每个样本一个标量，只缩放 `W_g g_i`。context 和 final 的直接条件都是 `E_t+E_y`；它们可经主干间接获得语义信息。[B 引用的共享实现](../PixelDiTv2_cond_RAEv2/pixel_conditioning.py) · [H 的同内容实现](pixel_conditioning.py)
3. **FM 与 REPA。** Pixel 独立取 `t=sigmoid(N(-0.8,0.8²))`，从同一 `x_t` 算真实与预测速度，分母为 `max(1-t,0.05)`，对 RGB 元素取 MSE。启用 REPA 时，对每个 image patch 的学生特征通过三层 MLP 投影，和冻结 teacher 的同位置特征算 `mean(1-cosine)`，总损失为 `L_FM + 0.5*L_cos`。teacher 始终看同一张 **clean** 图，即便该样本对 Pixel 丢了 y 或 g；梯度回传学生投影和读层之前的主干。DINOv2-B/14 teacher 用 ImageNet 标准化，再将 256 图缩到 224，去掉 prefix，得到 16×16 个 768 维 targets。B/H 的 DINOv2 teacher、投影构造器和 cosine 实现文件相同，学生宽度分别为 768/1280。B 的 DINOv3-L teacher 另用 256 图上的末层 `x_norm_patchtokens`（1024 维），不是用作 grounding 的 k=7 聚合。无 REPA 时不加载 teacher、不求 cosine；H 仍保留冻结投影以兼容 checkpoint。[B 的 DINOv2 接线](../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred_repa/pixel_conditioning.py) · [H 的 REPA](repa.py) · [H 的训练调用](denoiser.py) · [B 的 DINOv3 teacher](../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred_repa_dinov3l/repa.py)
4. **推理与评估。** 先用冻结 DDT 的 EMA 按类别从噪声完整 Euler-100 采样（CFG 1、IG 1.78），一份 latent 在 Pixel 的 50 步上复用。Pixel 速度 CFG 用 `v_00 + 2*(v_11-v_00)`，最后一步 Euler，前面用 Heun。注意表题的区间记法：**Pixel** 源码在当前配置用严格的 `0.1 < t < 1`；**DDT IG** 的边界是包含端点的。B/H 的 Pixel 实现相同。在线均用 EMA 0.9999 和同类 ImageNet-256 Inception 参考统计；H 每次评估在 `fork_rng` 内重设 rank seed，B 的训练中在线评估直接使用当时 RNG。采样每卡 batch 也不同（B 256，H 64），分数不构成跨骨干的逐样本配对实验。[B 在线评估](../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred/engine_jit.py) · [H 在线评估](engine_jit.py)

## 实现审查与建议

- **有差异且会影响公平性：grounding 投影初始化。** B 的新投影起步输出严格为零；H 起步已有非零投影。零初始化的 AdaLN/输出头意味着这不等于 H 在第一个 forward 就有非零 RGB 响应，但 grounding 支路开始学习的条件不同。这是跨骨干因素，不能解释成同一骨干内换 teacher 时偷偷换了初始化方案。
- **有差异但属原配方：projection dropout。** 六份 checkpoint 的实参确认 B 为 0，H 为 0.2。H 只在 blocks 8–23 对 attention 输出投影和 FFN 使用该 dropout。因此 H 的 4–7 全在此范围外，12–19 全在范围内。这个机制与独立丢 y/g 是两件事。另有一个非当前配置的限制：H 原版 attention 虽接收 `attn_drop`，SDPA 调用固定 `dropout_p=0.0`；本次六组 `attn_dropout=0`，不影响表中结果。
- **训练量核对。** 两边有效 global batch 都是 1024，B 为 8×128，H 为 8×64×累积 2；使用 AdamW、相同 betas (0.9,0.95)、峰值 LR 2e-4、weight decay 0。B warmup 5 epochs，H warmup 6255 次 optimizer 更新，随后均保持常数。H 在 optimizer 更新时才更新 EMA。日志里的可训练参数也与配置对应：B 四层无 REPA / DINOv2 REPA 为 134.28M / 136.05M；H 四层对应 960.47M / 964.73M，H 八层无 REPA 为 967.03M。
- **下一项有辨识力的对照。** 优先把 H 的 4–7 有/无 DINOv2 REPA 比到相同的更晚 epoch，同时记录 FID 和 IS；若 0.36 量级的差值仍重要，再用重复 seed 估计波动。要检验“REPA 读得太早/太晚”，可固定 H 的 grounding=4–7、teacher、权重及其他配置，仅移动 REPA 读层。要检验“gate 在哪里更好”，固定为四层再移动其位置。当前结果还无法把异号的 FID 归因到某一个机制。

## 验证范围

逐一读取了三份 JiT-B E80 和三份 PixelDiT2-H E20 checkpoint 的参数元数据、模型张量形状及训练日志；六份的 grounding stats SHA-256 均为 `40e57d9d38a267dc258043c081094d276382c29ebccc1bd8c38f4dd11e81ba77`。按实验 launcher 装配核对，并对照仓库里的原始模型。H 的 `modules.py` 对原文件的实质增加仅为 gate；B 的 DINOv2 / DINOv3 REPA 学生模型文件相同。指定的 B 基线目录本身不含 REPA teacher，审查使用了其两个实际训练的兄弟目录。

在 CPU 上验证了 H 的 [grounding / context 测试](tests/test_grounding.py) 与 [训练、采样、EMA 测试](tests/test_pipeline.py)，以及 B 的官方单次 DDT IG 对照、独立 mask、CFG、post-block 特征与 REPA 回传/恢复测试。另做了一个非零输出的数值对照：给缩小宽度的原 PixelDiT2 和改版加载相同主干权重，在 256×256 输入下分别关闭 grounding、或逐样本全丢 grounding，两种路径相对原版 null 分支的 RGB 最大绝对误差均为 `3.58e-7`。这些检查覆盖前向语义和接线；未重跑 GPU 训练，也不把单次实验的指标差异解释为因果结论。
