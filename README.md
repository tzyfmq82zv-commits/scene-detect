# Scene Detection

面向视频的实时人体动作检测系统。主线为九动作识别：YOLO11n-Pose 提取人体关键点，BoT-SORT 跟踪，骨架 + 外观双流分类器判定动作，可选 Qwen2.5-VL 二次复核。提供 PySide6 实时界面、命令行批处理和四个独立 VLM 脚本；仓库另保留一条独立的攀爬二分类支路。

> 模型权重、训练数据、测试视频和推理产物不在仓库中，需按本文在本地准备。

## 1. 类别

九动作（主模型输出）：

```text
running  falling  fighting  sitting  walking  kicking  waving  nodding  handshaking
```

无动作事件时界面显示 `normal`。主模型没有独立 `normal` 输出头，实验性十类模型仅用于后续研究。VLM 脚本另用 `uncertain` / `parse_error` 表示低置信与解析异常。

攀爬支路为二分类：`normal` / `wall_crossing`。

## 2. 环境安装

已验证环境：Windows + NVIDIA GPU，Python 3.11，PyTorch 2.11 + CUDA 12.8，TorchVision 0.26，Ultralytics 8.x，OpenCV 5.x，PySide6，Transformers / Accelerate / bitsandbytes / qwen-vl-utils。

```powershell
conda create -n SC python=3.11 -y
conda activate SC

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics opencv-python PySide6 numpy pandas
pip install transformers accelerate bitsandbytes qwen-vl-utils sentencepiece pillow
```

50 系显卡必须用 CUDA 12.8 或更新的 PyTorch。下文所有命令默认在 `SC` 环境、仓库根目录执行。

## 3. 准备模型与数据

### 模型权重

```text
scene_detect/yolo11n-pose.pt                        # YOLO11n-Pose 检测权重
scene_detect/runs_nine_full_softmax/best.pt         # 默认九动作主模型
scene_detect/runs_locomotion_softmax/best.pt        # 奔/走/踢专用分类器
scene_detect/runs_nine_normal_softmax/best.pt       # 实验：九动作 + normal
scene_detect/runs_kick_normal_softmax/best.pt       # 实验：kicking / normal
```

VLM 需本地完整模型目录（权重 + tokenizer + `config.json`），默认：

```text
D:\Models\Qwen2.5-VL-3B-Instruct
```

### 训练数据

主要来源：HMDB51（run / fall_floor / punch / sit / walk / kick / kick_ball / wave / shake_hands）、NTHU-DDD（nodding）、GMDCSA24（摔倒测试片段）。

默认特征目录：

```text
D:\SceneDetection\features\yolo17_nine_full
D:\SceneDetection\features\yolo17_nine_normal_full   # 含 normal 的实验目录
```

脚本内的 `D:\SceneDetection`、`D:\HMDB51`、VLM 模型路径均为本机默认值，迁移到别的机器时按实际修改。

## 4. 跑起来：最常用命令

### 4.1 实时界面（主流水线）

```powershell
python scene_detect\app_qt.py
```

默认加载九动作模型 + 奔/走/踢分类器 + VLM 二次确认；若默认测试视频存在会自动播放。

```powershell
# 关掉 VLM，只跑轻量实时检测
python scene_detect\app_qt.py --no-vlm

# 指定视频和分类器
python scene_detect\app_qt.py --source "D:\path\video.mp4" `
  --classifier ".\scene_detect\runs_nine_full_softmax\best.pt"
```

Windows 下可直接双击 `app_qt.py`（入口会调用本机 `SC` 环境的 `pythonw.exe`，换机器需改路径）。

### 4.2 命令行批处理（输出标注视频 + 事件 JSON）

```powershell
python scene_detect\run_video.py `
  --source "D:\path\video.mp4" `
  --output ".\out.mp4" `
  --events ".\events.json" `
  --imgsz 640 `
  --temporal-confirmations 3
```

默认输出目录 `D:\SceneDetection\output`。

### 4.3 VLM 准实时识别界面（新增）

不加载九分类模型，直接由 Qwen2.5-VL 读帧识别九动作。打开窗口后**先点 Load Model** 预热，再点 Start Live Recognition 开始边播边识别。

```powershell
python scene_detect\adapters\vlm_live_viewer.py
```

默认视频 `scene_all_categories_no_gap.mp4`、5 秒一窗、每窗 16 帧，结果增量写入 `vlm_live_recognition.json`。3B VLM 做不到逐帧 25fps，此脚本是"播放不中断 + 进入窗口后台异步推理 + 结果随到随显示"。

### 4.4 VLM 整段离线识别（新增）

```powershell
python scene_detect\adapters\vlm_recognize.py
python scene_detect\adapters\vlm_recognize.py --source "D:\video.mp4" --window 3 --frames 8 --output result.json
```

输出 `vlm_recognition.json`，含 `windows` / `events` / `summary`；不读取 timeline 标注，避免标签泄漏。

### 4.5 VLM 结果回放查看器（新增）

```powershell
python scene_detect\adapters\vlm_qt_viewer.py
python scene_detect\adapters\vlm_qt_viewer.py --json result.json --source "D:\video.mp4"
```

播放视频并在右侧表格显示每个窗口的动作、置信度、证据；播放到对应时间时顶部横幅显示当前结果。

## 5. 脚本速查表

所有脚本位于 `scene_detect/` 或其 `adapters/` 子目录，均用 `SC` 环境 Python 运行。

| 脚本 | 作用 | 典型命令 |
|---|---|---|
| `app_qt.py` | 主流水线实时界面 | `python scene_detect\app_qt.py --no-vlm` |
| `run_video.py` | 命令行批处理，导出事件 JSON | `python scene_detect\run_video.py --source in.mp4 --output out.mp4` |
| `train.py` | 九动作 / 专用分类器训练 | 由 `train_*.ps1` 调用 |
| `running_rule.py` | 奔跑速度规则与阈值标定 | `python scene_detect\running_rule.py --calibrate --save ...` |
| `vlm_confirmer.py` | 主流水线里的 VLM 二次确认模块 | 被 `app_qt.py` 调用 |
| `train_climb.py` / `run_climb.py` / `evaluate_climb.py` | 攀爬二分类训练 / 推理 / 评估 | 见第 9 节 |
| `adapters/prepare_hmdb_videos.py` | HMDB51 视频格式转换 | 训练流程第 1 步 |
| `adapters/build_yolo17_nine_manifest.py` | 生成九动作训练清单 | 训练流程第 2 步 |
| `adapters/extract_new.py` | YOLO17 骨架特征提取 | 训练流程第 3 步 |
| `adapters/extract_appearance_new.py` | ResNet18 外观特征提取 | 训练流程第 4 步 |
| `adapters/make_nine_action_test_video.py` | 生成九动作拼接测试视频 | 制作测试集 |
| `adapters/evaluate_timeline.py` | 按时间线统计覆盖率与误报 | 验收阶段 |
| `adapters/vlm_check.py` | 单段视频 VLM 复核 | `python ...\vlm_check.py --source v.mp4 --start 10 --duration 5` |
| `adapters/vlm_batch_validate.py` | VLM 批量验证 | `python ...\vlm_batch_validate.py --manifest manifest.csv` |
| `adapters/vlm_architecture.py` | VLM 架构/提示词实验 | 离线研究 |
| `adapters/vlm_recognize.py` | 整段视频 VLM 离线识别（新增） | 见 4.4 |
| `adapters/vlm_live_viewer.py` | VLM 准实时识别界面（新增） | 见 4.3 |
| `adapters/vlm_qt_viewer.py` | VLM 结果回放查看器（新增） | 见 4.5 |
| `adapters/vlm_generalization_test.py` | 独立视频泛化测试 + 混淆矩阵（新增） | 见 8.3 |
| `adapters/prepare_frame_folders.py` | 整理帧目录（新增） | 数据准备 |
| `adapters/prepare_nthu_nodding.py` | 准备 NTHU-DDD 点头数据（新增） | 数据准备 |
| `adapters/prepare_ntu60_gesture.py` | 准备 NTU60 手势数据（新增） | 数据准备 |
| `adapters/prepare_ntu_nine_actions.py` | 准备 NTU60 九动作数据（新增） | 数据准备 |
| `adapters/build_six_vlm_validation_set.py` | 构建六类 VLM 验证集（新增） | 数据准备 |
| `adapters/prepare_climb.py` 等 | 攀爬支路数据准备、难负样本挖掘 | 见第 9 节 |

## 6. 架构

```text
视频帧
  +-> YOLO11n-Pose：人体框 + 17 关键点
  |       +-> BoT-SORT：稳定 Track ID
  +-> 每条轨迹最近 32 帧
          +-> 骨架归一化 -> ST-GCN ------------> 256 维
          +-> 8 帧人体裁剪 -> ResNet18 -> Conv1d -> 128 维
                                              拼接 384 维
                                                   |
                                          九分类 softmax
                                                   |
                                  奔/走/踢专用分类器 + 稳定/投票/冷却/约束
                                                   |
                                   Qt 界面 / JSON 事件 / 报警声音
```

| 模块 | 模型 | 说明 |
|---|---|---|
| 人体检测 | YOLO11n-Pose | 1 个 person 类，17 关键点 |
| 跟踪 | BoT-SORT | 默认 `botsort.yaml` |
| 骨架特征 | ST-GCN | 9 个时空图卷积块，输出 256 维 |
| 外观特征 | ImageNet ResNet18 | 每帧 512 维，默认 8 帧 |
| 外观时序编码 | Conv1d | 512 -> 256 -> 128 |
| 主分类器 | DualStream | 九动作 softmax，约 313 万参数 |
| 专用分类器 | DualStream | 奔跑、走路、踢腿 |
| VLM | Qwen2.5-VL-3B-Instruct | 可选，4-bit 推理 |
| 攀爬支路 | ResNet18 + 时间注意力池化 | Normal / Wall crossing |

主分类器输入：骨架 `(batch, 3, 32, 17)`，外观 `(batch, 512, 8)`。

每 6 帧执行一次动作分类；奔/走/踢歧义时调用专用分类器；动作需连续一致才切换；低优先级动作执行跨类冷却；投票 + 物理运动约束共同决定事件。

## 7. 训练与测试

### 训练

```powershell
.\train_nine_full.ps1 -Epochs 40 -BatchSize 16      # 全量九动作主模型
.\train_locomotion.ps1 -Epochs 30 -BatchSize 16     # 奔/走/踢专用分类器
.\train_nine_normal.ps1                              # 实验：九动作 + normal
.\train_kick_normal.ps1                              # 实验：kicking / normal
```

`train_nine_full.ps1` 依次执行：HMDB51 转换 → 清单生成 → YOLO17 骨架特征 → ResNet18 外观特征 → 九分类训练。固定测试来源由 `nine_holdout_sources.txt` 排除。`train.py` 支持 `--single-label`、交叉熵 softmax、类别频率加权、`--group-column video_uid`、`--init-from`、`--freeze-epochs`、每类阈值扫描。

### 测试验收

```powershell
.\test_nine_full.ps1 -TemporalConfirmations 3
```

输出 `*_annotated.mp4` / `*_events.json` / `*_summary.json`，再由 `evaluate_timeline.py` 统计九动作覆盖、正确/错误事件、正常段与过渡段误报。

最近一次本机固定测试集结果：动作覆盖 9/9，正常段误报 0，过渡段误报 0，错误动作事件 3，约 42 fps。**这只是固定合成测试集结果，不代表现场部署精度。**&#8203;

## 8. VLM 独立识别工具（新增）

四个脚本不改主流水线，分类标签统一为英文。

### 8.1 准实时识别

```powershell
python scene_detect\adapters\vlm_live_viewer.py
# 可调：--window 3 --frames 16 --no-fall-recheck --no-nodding-recheck
```

### 8.2 离线整段识别

```powershell
python scene_detect\adapters\vlm_recognize.py
```

### 8.3 泛化验证（独立视频批量测准确率）

```powershell
python scene_detect\adapters\vlm_generalization_test.py `
  --dataset-root "D:\SceneDetection\datasets\hmdb51_org" --per-class 3
python scene_detect\adapters\vlm_generalization_test.py --source "D:\my.mp4" --classes "normal,dancing,jumping" --label dancing
```

输出 `generalization_result.json`，含每类准确率、总体准确率与混淆矩阵。目录名映射的 ground truth 只用于评分，不喂给 VLM。

### 8.4 结果回放

```powershell
python scene_detect\adapters\vlm_qt_viewer.py
```

说明：这些是零样本 VLM 推理，不使用项目训练权重，也不读取标注作为输入；3B 模型推理较慢，8GB 显存建议 4-bit。原 `vlm_check.py` / `vlm_batch_validate.py` 仍是主流水线里的复核与批量验证工具。




```

修改特征提取、归一化、输入尺度或外观裁剪后，必须重新训练并执行真实视频端到端验收。
