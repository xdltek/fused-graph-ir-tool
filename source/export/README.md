# graphir-export · GraphIR 导出工具

将 ONNX 图像模型转换为 RPP 设备执行图，并在设备上回放校验。以下命令在导出工具目录执行。

## 模型要求

模型采用静态 FP32 ONNX，输入为 `images [1, 3, 640, 640]`。工具根据输出结构和任务元数据选择检测、分割或原始张量输出。支持范围和校验结果见[支持模型清单](SUPPORTED_MODELS.md)。

默认使用内置样例。可通过 `--image ./test.png` 指定 640 × 640 PNG 或 JPEG。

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
./graphir-export -m /path/to/model.onnx --output output/model
```

工具自动创建 `output/model/`。父目录 `output/` 可复用。若 `model/` 已存在，即使为空，导出也会终止。再次导出可指定 `--output output/model_v2`。

| 生成目录 | 内容 |
| --- | --- |
| `output/model/deploy/` | 运行清单、图结构、权重、设备模块和样例输入 |
| `output/model/validation/` | 适配模型、校验日志及结果 |

终端显示 `GraphIR ready` 后，若执行工具安装于同级 `run/` 目录，可在本机运行以下命令。

```bash
../run/graphir-run --package output/model/deploy --output output/results
cat output/results/frame0/tensors.tsv
```

检测图在设备内存分配失败时会自动尝试分阶段导出。跨设备部署需完整复制 `deploy/`，保留 `run.txt` 和全部 `stage*` 子目录。该目录包含权重和样例输入，请按授权范围分发。

## CPU 与设备校验

```bash
./graphir-export -m /path/to/model.onnx --output output/checked --verify
```

`--verify` 对比融合图和分阶段图的原生执行及 GraphIR 回放结果，并与 CPU 参考结果核对。检测与分割须使用含目标的图像。原始张量模式可由 ONNX 任务元数据自动选择，也可通过 `--raw` 指定。此模式要求单个静态 FP32 输出 `output0`，批量大小为 1。

| 位置（相对 `output/checked/validation/`） | 内容 |
| --- | --- |
| `summary.json` | 导出状态、模型接口及校验结论 |
| `graph/reports/` | 在 `detection/`、`segmentation/` 或 `raw/` 下查看 `summary.json` |
| `graph/reports/detection/`、`graph/reports/segmentation/` | `comparison_panel.png` 对照图 |

`PASS_WITH_WARNING` 会生成部署目录并记录置信度跨阈值的候选，实际目标数可能与 CPU 不同。校验失败时不生成部署目录。详见[校验规则](SUPPORTED_MODELS.md#warning)。

若系统提示缺少共享库，可运行 `ldd libexec/fused-graph-tool` 检查 SDK、yaml-cpp、JPEG 和 PNG 依赖。
