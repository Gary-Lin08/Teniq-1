# 交接规格:把新模型接进 Teniq 引擎(2026-12-02)

给负责 Teniq-1 仓库(`Gary-Lin08/Teniq-1`)的会话。本文件里的路径都相对于训练会话的文件夹;
这边不修改 Teniq-1 仓库。分数以 `release/benchmarks/*.json` 为准,宣传口径以 [claims.md](claims.md) 为准。

## 1. 球追踪定稿模型(BallNet hr768)

| 项目 | 内容 |
|---|---|
| 权重 | `runs/hr768/final.pt`(PyTorch,约 6 MB) |
| sha256 | `b33850277e563bb2645c173a809e7a534353875f35aef620160bf5b21e572906` |
| 参数量 | 148 万(轻量 HRNet,`ballnet/model.py` 的 `BallNet`) |
| 存档格式 | `torch.load(path, weights_only=True)` 得到字典;用 `state["ema"]`(EMA 权重)和 `state["size"]`(`[768, 432]`,宽、高) |
| 输入张量 | `B × 9 × 432 × 768`,`float32`,取值 `[0, 1]`(即 `uint8 / 255`,**不做均值方差归一化**) |
| 通道顺序 | 连续 3 帧,每帧 **BGR**(OpenCV 原生顺序),按时间先后在通道维拼接:`[t0 的 B,G,R, t1 的 B,G,R, t2 的 B,G,R]` |
| 缩放 | 等比缩放到 768×432 内,`cv2.INTER_LINEAR`,不足处补 0(黑边居中);16:9 视频没有黑边。训练时 1280×720 → 768×432 用的是 `INTER_AREA`(`ballnet/data.py:42`),推理代码用 `INTER_LINEAR`(`ballnet/infer.py:43`);基准分数是用训练时那套读图方式算的 |
| 输出张量 | `B × 3 × 432 × 768`,**logits**,每个通道对应输入的一帧;取 `sigmoid` 得到球的概率热图 |
| 帧数与步长 | 窗口 3 帧,步长 1;每一帧被最多 3 个窗口覆盖,把这 3 个概率图取平均后再解码(`ballnet/infer.py:127` `iter_heatmaps`)。不足 3 帧的片段重复最后一帧 |
| 解码 | 概率 ≥ 0.3 的连通域(8 邻域),每个连通域取概率加权质心;最多保留最强的 3 个候选(`ballnet/data.py:118` `decode`,`ballnet/infer.py:57` `decode_source`) |
| 跟踪 | 滞后阈值跟踪:最强候选 ≥ 0.5 直接采纳;否则在上一段轨迹外推位置附近找 ≥ 0.3 的候选(`ballnet/tracking.py`,常数 `HIGH=.5, LOW=.3, REACH=3`,门限按帧率和画面宽度缩放)。常数在训练集上定死,没有在测试集上调 |
| 推理入口 | `ballnet.infer.infer_video(video, output_json, checkpoint=...)`;命令行 `python -m ballnet.infer`。只要热图:`load_checkpoint` + `iter_heatmaps` |
| 输出 JSON | 每帧 `{"frame", "x", "y", "score", "source": "detected"|"tracked"|null, "candidates": [...]}`,文件头带 `fps`、`size`、`checkpoint_sha256` 和全部参数 |
| 导出 | `ballnet/export.py` 可导出 TorchScript / ONNX。**注意**:`ballnet/exported/` 里现有的 TorchScript 是 512 分辨率那一版(sha256 `d0f2a990…`),不是定稿模型。定稿模型的 Core ML 版本见第 4 节 |

### 坐标约定(全链路只有这一种)

- 输出的 `(x, y)` 是**源视频像素下标**:左上角那个像素的**中心**是 `(0, 0)`,不是 `(0.5, 0.5)`。TrackNet 数据集的标注也是这个约定。
- 源视频先由 OpenCV 按旋转元数据摆正(`CAP_PROP_ORIENTATION_AUTO`),坐标指摆正后的画面。
- 内部换算统一走"连续坐标":下标 `i` 的像素中心在 `i + 0.5`,缩放后再减 `0.5`。
  热图下标 `j` → 源下标:`(j + 0.5 − 黑边) × 源宽 / 缩放后宽 − 0.5`(`Letterbox.to_source`,`ballnet/infer.py:46`)。
- 如果 Teniq 引擎内部用"像素中心在 0.5"的连续坐标,接入时在边界上统一加 0.5,不要在别处再补。

## 2. 视频击球 / 弹跳模型(tspot,800MF)

状态(2026-12-02 23:58):两个正式模型都已训完。按验证集选定的方案是**两模型逐帧概率平均 + 软 NMS 窗 1**,测试集只打了一次分:
mAP @0 / @1 / @2 / @4 = 69.33 / 97.05 / 97.80 / 98.00(官方 200MF 在同一份视频上 63.41 / 96.02 / 97.51 / 97.81)。
第二个成员:`runs/tspot-final-400/best.pt`,sha256 `f811f9c17ebd4e484738ce8b60c469de52b0162f88ca1e1488b6daf3b5ae5c35`,RegNet-Y 400MF,其余与下表相同。
单个模型各自的测试集分数没有单独读取和报告(预登记只对选定方案打分)。

| 项目 | 内容 |
|---|---|
| 权重 | `runs/tspot-final-800/best.pt`(约 117 MB,含优化器和随机数状态;公开前要另存只含权重的版本) |
| sha256 | `ea9bc3539b90c2cd128b4ee09c7de3d1a8c8278149c0aec6a909d2e218750e75` |
| 结构 | torchvision RegNet-Y 800MF + 残差块内 Gate-Shift 时序模块 + 双向 GRU(隐层 256)+ 线性分类头;`tspot/model.py` 的 `Spotter` |
| 存档格式 | `torch.load(path, weights_only=False)`(可信本地存档);用 `checkpoint["ema"]["shadow"]`,类别在 `checkpoint["classes"]`,结构参数在 `checkpoint["model_config"]` |
| 输入张量 | `B × T × 3 × 224 × W`,`float32`,**RGB**,`uint8 / 255` 后按 ImageNet 均值 `(0.485, 0.456, 0.406)`、方差 `(0.229, 0.224, 0.225)` 归一化(`tspot/data.py` `prepare_batch`) |
| 分辨率 | 视频先缩到**高 224**、保持宽高比(16:9 时宽 398)。训练时随机裁出宽 224 的窗口,评估时用整幅宽度 |
| 帧数 | 窗口 `T = 100` 帧,步长 50,片段两端各补 5 帧零帧(`window_starts`,`tspot/data.py:142`)。帧率按片段原始帧率(数据集里是 25 / 30 fps),不重采样 |
| 输出张量 | `{"logits": B × T × 7}`;第 0 类是背景,1–6 依次是 `far_court_bounce, far_court_swing, far_court_serve, near_court_bounce, near_court_swing, near_court_serve` |
| 后处理 | 对 logits 取 `softmax`;重叠窗口的概率按帧取平均;前景概率 ≥ 0.01 的 (帧, 类别) 都作为候选事件(`tspot/metric.py:129` `score_events`),再做 NMS。规则在 `tspot/postprocess.py`(`nms1`、`snms2` 等) |
| 推理入口 | `python -m tspot.evaluate --checkpoint … --labels … --clips … --split … --output …`;逐帧概率存到 `OUTPUT/scores/<video>.npz`。任意单个视频的入口还没有封装,接入时照 `tspot/evaluate.py:18` 的 `evaluate` 写 |
| 输出的帧号 | 片段内的帧下标(从 0 开始),事件帧 = 球触地 / 触拍的那一帧 |

**使用范围**:这个模型只在职业比赛转播画面上训练过(美网、温网,28 场)。在业余手机机位上的表现没有测过,
而且业余击球基准不公开视频(见 TODO 6.2),目前**不能**把它当作业余视频上可用的模型来宣传或接入。

## 3. Teniq 引擎里的坐标偏移缺陷(原 TODO 3.5 提到的"半像素偏移")

**位置**(Teniq-1 当前 `main`,提交 `85e05ef`):

- `engine/tennis_engine/ball.py:42` `decode_candidates(..., pixel_centers: bool = True)`,
  第 51 行 `offset = .5 if pixel_centers else 0.`,第 64–65 行 `(x + offset + 质心) * output_size / width`。
- 走到这条默认路径的调用处:`engine/tennis_engine/analysis.py:447`
  `decode_candidates(heatmap, (width, height), k=CANDIDATE_COUNT)`,也就是正式分析流程。
- 同一文件的 `decode_heatmap`(第 23 行)传的是 `pixel_centers=False`,没有这个问题。

**成因**:训练目标 `engine/tennis_engine/dataset.py:133` 把标注下标 `p` 直接乘比例放到热图上(`p × 640/1280`),
解码时默认又加了半个热图像素再乘回去。一来一回的结果是 `p + S/2`,其中 `S = 源宽 / 热图宽`。
所以它不是固定的"半像素",而是随分辨率变大:

| 输出分辨率 | 偏移(x、y 两个方向都偏,方向是右下) |
|---|---|
| 1280×720 | +1.0 像素 |
| 1920×1080 | +1.5 像素 |
| 3840×2160 | +3.0 像素 |

**复现**(只读,不改仓库):

```bash
python bench/handoff/half_pixel_repro.py /path/to/Teniq-1/engine
```

2026-12-02 的实际输出:1280×720 下默认路径平均偏 `(+1.02, +0.95)` 像素,`decode_heatmap` 偏 `(+0.02, −0.05)`;
1080p 下 `(+1.54, +1.43)`;4K 下 `(+3.07, +2.86)`。

**影响**:12 月 1 日在 TrackNet 测试集(第 8–10 局,4 像素口径,旧 TrackNet 模型)上量过:
把引擎输出的候选坐标各减 1 像素,清洗后轨迹的 F1 从 85.0% 升到 88.3%,第 9–10 局从 82.4% 升到 86.2%。
当时只试了"减 0"和"减 1"两种。原始候选文件在 `/tmp` 里,已随重启丢失,所以这两个数现在只能靠重新导出候选来复算。
对下游的影响:界内外判定和球速都建立在这个坐标上,4K 视频上 3 像素的系统偏移对压线球判定不可忽略。

**建议的修法**(由 Teniq-1 那边决定):`analysis.py:447` 传 `pixel_centers=False`;或者把默认值改成 `False`
并把训练目标改成"连续坐标"渲染。改完用上面的脚本确认偏移回到 0 附近,再重跑 `tracknet-benchmark`。
换成 BallNet 后这个问题自然消失,因为 BallNet 的训练目标和解码用的是同一套连续坐标(第 1 节)。

## 4. 端上版本(Core ML)

| 项目 | 内容 |
|---|---|
| 文件 | `release/coreml/ballnet-hr768.mlpackage`(mlprogram,FP16,2.6 MB),由 `cml/convert_bench.py` 从定稿权重转换(coremltools 9.0,torch 2.7.1) |
| 输入 | `frames`:`1 × 9 × 432 × 768`,`float32`,`[0, 1]`,3 帧 BGR(与第 1 节相同;**不是** Core ML 的图像类型,调用方自己做缩放和通道拼接) |
| 输出 | `logits`:`1 × 3 × 432 × 768`;取 `sigmoid`、按帧平均、解码、跟踪都在模型外做(第 1 节) |
| 与 PyTorch 的一致性 | 13 个真实窗口上,概率图最大绝对差 0.0024(Neural Engine)/ 0.0015(GPU) |
| 整段轨迹的一致性 | 同一段 748 帧视频,Core ML(Neural Engine)与 PyTorch(都不做翻转平均)相比:每一帧"找到 / 没找到"完全一致;587 个都找到的帧里 99.7% 相差不到 1 像素,有 2 帧选了不同的候选(`release/coreml/track-parity.json`) |
| 模型单次耗时 | Apple M4(Mac Mini,macOS 26.5)Neural Engine:中位数 **25.6 毫秒 / 次**(10%–90% 分位 25.2–26.1);GPU 43.3 毫秒;仅 CPU 222 毫秒。从 Python 调用,含输入输出拷贝 |
| 端到端每帧耗时 | 1080p / 30 fps 视频共 748 帧,逐帧滑窗(每帧一次调用):**51.3 毫秒 / 帧**,其中推理 39.4、解码 + 缩放 + 后处理 11.9;即 19.5 帧/秒,实时的 0.65 倍 |
| 结论 | 按基准所用的逐帧方案,在 M4 上**达不到 30 帧实时**。每 3 帧调用一次可以把推理降到约三分之一,但那种方案的精度没有测过,不能直接换。没有在 iPhone 上测过 |
| 结果文件 | `release/benchmarks/ballnet-coreml-performance.json` |

## 5. 结果文件

`release/benchmarks/*.json`,由 `bench/handoff/export_results.py` 从原始结果生成,字段对齐 Teniq-1 的
`models/benchmarks/*.json`(`schema_version`、`dataset`、`split`、`date`、`checkpoint.sha256`),并且每个指标都带
分子分母(`counts`)、95% 区间和 bootstrap 单位。

| 文件 | 内容 | 状态 |
|---|---|---|
| `ballnet-wasb-benchmark.json` | 球追踪,WASB 协议,第 8–10 局 | 已生成 |
| `ballnet-vs-wasb-paired.json` | 与 WASB 官方权重的逐片段配对比较 | 已生成 |
| `tspot-e2espot-benchmark.json` | 视频击球模型,E2E-Spot 网球测试集 | 等测试集打分 |
| `ballnet-coreml-performance.json` | Core ML 单次耗时和端到端每帧耗时 | 等测速 |
| `amateur-ball-benchmark.json` | 业余球追踪测试集 | 等人工校对 |
