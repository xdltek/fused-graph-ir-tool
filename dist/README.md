# GraphIR 工具使用指南 · 1.6.12.x

GraphIR 描述 RPP 设备上的算子、执行依赖和输入输出张量。以下示例使用 YOLO11s-seg 640 × 640 模型，命令均在本目录执行。

![模型导出、GraphIR 部署目录和设备执行流程](graphir-workflow.svg)

| 环境 | 导出端 | 执行端 |
| --- | --- | --- |
| 已验证平台 | Ubuntu 20.04 x86_64、XDL SDK 1.6.12.1、Python 3.13 | Ubuntu 20.04 x86_64、配套 RPP 驱动和系统 C/C++ 运行库 |
| 工具 | `export/graphir-export` | `run/graphir-run` |
| 输出目录 | 工具自动创建，已有目录即使为空也会被拒绝 | 工具自动创建，也可使用已有空目录 |

两端均需启动配套的 `rpp_server`。已有完整部署目录时，仅需执行第 2 节。

## 1. 导出 GraphIR

首次使用时安装导出端依赖。Python 包及版本见 `export/requirements.txt`。

```bash
sudo apt-get install libyaml-cpp0.6 libjpeg-turbo8 libpng16-16 libgl1 libglib2.0-0
python3.13 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r export/requirements.txt
```

通过 `-m` 指定 ONNX 模型路径，将 `/path/to/model.onnx` 替换为实际路径。再次打开终端时，先执行 `source .venv/bin/activate`。

```bash
./export/graphir-export -m /path/to/model.onnx --output output/yolo11s
```

终端显示 `GraphIR ready` 后，完整的部署目录位于 **`output/yolo11s/deploy/`**。再次导出时，请更改目录名，例如 `output/yolo11s_v2`。

## 2. 执行 GraphIR

```bash
./run/graphir-run --package output/yolo11s/deploy --output output/results
od -An -t d4 output/results/frame0/count.bin
cat output/results/frame0/tensors.tsv
```

默认使用导出时保存的图像。第二条命令读取目标数量，第三条命令列出输出张量。指定其他 640 × 640 图像时，在执行命令中添加 `--input ./test.png` 并更改结果目录。

跨设备部署时，将 `run/` 与完整的 `deploy/` 复制到同一父目录，在该目录执行 `./run/graphir-run --package ./deploy --output results`。执行端无需 ONNX、OpenRT 或 Python。

模型规格和校验方法见 `export/README.md`。批量执行和张量格式见 `run/README.md`。
