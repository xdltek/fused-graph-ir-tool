# graphir-export · GraphIR 导出工具

将 YOLO11-seg ONNX 模型转换为 RPP 设备执行图，并在设备上回放校验。以下命令在导出工具目录执行。

## 模型要求

| 项目 | 已验证规格 |
| --- | --- |
| 模型 | YOLO11n/s/m/l/x-seg，80 类，静态 FP32 ONNX，不含 NMS |
| 输入 | `images [1, 3, 640, 640]` |
| 输出 | `output0 [1, 116, 8400]`、`output1 [1, 32, 160, 160]` |
| 校验图像 | 默认使用内置样例。可通过 `--image ./test.png` 指定 640 × 640 PNG 或 JPEG |

## 安装运行依赖

已验证环境为 Ubuntu 20.04 x86_64、XDL SDK 1.6.12.1 和 Python 3.13。请启动配套的 `rpp_server`，确认设备 0 可用。工具安装路径不能包含空格或冒号。

```bash
sudo apt-get install libyaml-cpp0.6 libjpeg-turbo8 libpng16-16 libgl1 libglib2.0-0
python3.13 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

[requirements.txt](requirements.txt) 列出模型转换、图像处理和校验所需的 Python 包。新终端中执行导出命令前，使用 `source .venv/bin/activate` 激活环境。

## 导出与执行

通过 `-m` 指定 ONNX 模型路径，将 `/path/to/model.onnx` 替换为实际路径。

```bash
./graphir-export -m /path/to/model.onnx --output output/yolo11s
```

工具自动创建 `output/yolo11s/`。父目录 `output/` 可以已存在。若 `yolo11s/` 已存在，即使为空，导出也会终止。再次导出可指定 `--output output/yolo11s_v2`。

| 生成目录 | 内容 |
| --- | --- |
| `output/yolo11s/deploy/` | 运行清单、图结构、权重、设备模块和样例输入 |
| `output/yolo11s/validation/` | 适配模型、校验日志及结果 |

终端显示 `GraphIR ready` 后，若执行工具安装于同级 `run/` 目录，可在本机运行以下命令。

```bash
../run/graphir-run --package output/yolo11s/deploy --output output/results
cat output/results/frame0/tensors.tsv
```

跨设备部署需完整复制 `deploy/`。该目录包含权重和样例输入，请按授权范围分发。

## 分割结果校验

```bash
./graphir-export -m /path/to/model.onnx --output output/checked --verify
```

`--verify` 对比融合图和分阶段图的原生执行及 GraphIR 回放结果，并与 CPU 参考结果核对。校验图像须包含可检测目标。

| 项目 | 判定条件或路径 |
| --- | --- |
| 目标匹配 | 同类目标一一匹配，检测框 IoU ≥ 0.90，掩码 IoU ≥ 0.95 |
| 分割对照图 | `output/checked/validation/graph/reports/segmentation/comparison_panel.png` |
| 导出状态与日志 | 输出目录下的 `validation/summary.json`、`validation/graph.export.log` |

若系统提示缺少共享库，可运行 `ldd libexec/fused-graph-tool` 检查 SDK、yaml-cpp、JPEG 和 PNG 依赖。
