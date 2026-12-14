# LiLa-WAM 的 LIBERO 语言条件

现有 LIBERO 模型在评测时用 `task.language` 查找已知任务的 VTT。VTT 是同一任务的示范末帧与首帧的 DINOv3 CLS 差向量，先跨相机平均，再跨示范平均。输入网络的是这个 1024 维向量。新配置保留这条路径，同时把原始文本编码成词级特征。历史评测汇总的 90.33% 来自不同评测设置下的 1,084/1,200 次成功，覆盖 Spatial、Goal、Long。Object 在该汇总中没有记录。该值用于了解现状，提升幅度以同协议重跑为准。[基线汇总](eval/libero_eval_summary.csv)

## 输入、输出与监督

`B` 是 batch 大小，`L=64` 是文本张量长度。训练从 LeRobot v3 `meta/tasks.parquet` 的 `task` 列按每条示范的 `task_index` 取原始英文指令。评测用官方 LIBERO 的 `task.language`。固定版本的 MiniLM 在 CPU 上生成每条指令的最后一层词元特征，缓存后复用。掩码保留有效词元及特殊词元，屏蔽 padding。超过 64 个词元的指令会报错。MiniLM 冻结，训练数据和评测使用同一套分词和编码逻辑。[LIBERO 官方接口](https://github.com/Lifelong-Robot-Learning/LIBERO) · [MiniLM 模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

| 模块 | 输入 | 输出 |
|---|---|---|
| DINOv3 与层融合 | 当前时刻的外部、腕部 RGB 图像 `[B,2,3,256,256]`，按 ImageNet 归一化 | `-8`、`-4` 两层分别输出 `[B,522,1024]`，沿通道拼接并投影回 `[B,522,1024]` |
| MiniLM | `B` 条原始指令 | `language_tokens [B,64,384]`、布尔 `language_mask [B,64]` |
| 语言条件视觉查询 | 原有 64 个可学习视觉查询 `[B,64,768]` 作为 Q，MiniLM 词元提供 K/V，注意力宽度 128，4 头 | 注意力结果投影为 `[B,64,768]` 的残差，加在原查询上，再由现有视觉 adapter 读取 DINOv3 特征，输出 `[B,64,768]` |
| 语言条件任务 token | 对有效词元做掩码平均，得到 `[B,384]`，经 LayerNorm 和线性投影 | `[B,1,768]` 的残差，加到由 VTT 投影得到的任务 token 上 |
| DiT 动作专家 | 64 个视觉 token、1 个任务 token、2 个 register、当前状态 `[B,1,8]`、带噪动作 `[B,12,7]` 和 flow 时间 `[B]` | 速度场 `[B,12,7]`，以及未来特征解码器使用的 68 个条件 token `[B,68,768]` |
| 未来特征解码器 | DiT 的 68 个条件 token，训练时使用 | 预测 `[B,512,1024]`。监督目标是当前帧后第 12 帧、两路 DINOv3 `-4` 层的 patch 特征 |

当前状态的 8 维是末端位置 3 维、轴角 3 维和两维夹爪关节位置。训练动作是同一段示范中从当前时刻开始的 12 步，每步有 3 维平移控制、3 维旋转控制和 1 维夹爪控制。原有动作和状态 min/max 归一化、flow matching MSE 和未来特征余弦损失继续使用，辅助损失系数为 0.5。新增模块有 592,128 个可训练参数。两条残差的输出投影初始化为零，加载原 VTT 权重后保留初始策略。冻结的 MiniLM 另有约 22.7M 参数，语言特征在每条指令首次处理时计算。[MiniLM 权重元数据](https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2)

评测时每次规划用当前双视角、状态和已缓存的指令特征，目标 VTT 来自训练准备文件。DiT 从高斯噪声开始执行 10 步 Euler 积分，复用这次规划的视觉和任务 token。积分输出反归一化成 `[12,7]`，夹爪值按 `1 - 2 * g` 映射到模拟器约定，再裁剪至 `[-1,1]`。每次公开回路执行前 6 步并重新读取观测。`model.use_task_cond: false` 可训练纯文本条件对照，此时任务 token 由原有类型嵌入和语言残差组成，推理只需要图像、状态和文本。

## 微调和同协议评测

从仓库根目录执行。`model.language.encoder` 支持固定版本 Hub 模型或本地下载目录。`--init_from` 载入模型权重并重建优化器，纯文本版本也可用同一个 VTT checkpoint 初始化。默认配置以 4 个 epoch 和 `4e-5` 起始学习率进行微调。

```bash
python train.py --config configs/libero_language.yaml \
  --init_from outputs/checkpoints-libero-15epoch/checkpoint_epoch_15.pt \
  --save_dir outputs/libero_language
```

对照组用同一 YAML 的副本删除 `model.language`，使用同一初始化权重、数据、seed、学习率、batch size 和训练步数，再单独微调。保留第 15 轮原始权重作为历史起点。设置 `BASELINE_CKPT` 和 `LANGUAGE_CKPT` 指向两组微调后的具体文件，各自从 checkpoint 同目录读取配置。

```bash
python eval_libero.py --checkpoint "$BASELINE_CKPT" \
  --save-dir eval/language_compare/vtt_seed42 --seed 42 --videos-per-outcome 0
python eval_libero.py --checkpoint "$LANGUAGE_CKPT" --language-mode correct \
  --save-dir eval/language_compare/correct_seed42 --seed 42 --videos-per-outcome 0
python eval_libero.py --checkpoint "$LANGUAGE_CKPT" --language-mode disabled \
  --save-dir eval/language_compare/disabled_seed42 --seed 42 --videos-per-outcome 0
python eval_libero.py --checkpoint "$LANGUAGE_CKPT" --language-mode shuffled \
  --save-dir eval/language_compare/shuffled_seed42 --seed 42 --videos-per-outcome 0
```

`disabled` 关闭两条文本残差，`shuffled` 使用同一 suite 中下一个任务的原始文本，两者都继续给当前目标任务正确的 VTT。这两个对照衡量同一权重对文本的依赖。正式比较用四套各 200 条，每项任务 20 条，并固定 EGL、图像尺寸、最大步数、执行步长和积分步数。`result.json` 记录每次 rollout 的 suite、任务、初始状态索引、seed、成功标记和步数，可按这些标识对齐。至少用多个 seed 重复，并报告四套及各任务的成功率、四套平均的配对提升及其 95% 置信区间。留意 Long 任务的差异，历史 EGL 同协议子集中为 248/300。同步记录训练显存峰值和每次规划延迟，分别衡量语言的增益和代价。
