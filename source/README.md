# 从源码构建 GraphIR 工具

两个工具是独立的 CMake 工程。构建脚本需要 Bash、CMake ≥ 3.15 和 C++17 编译器。下列命令均在仓库根目录运行。

| 目标 | 额外依赖 | 构建后的入口 |
| --- | --- | --- |
| [导图](export/README.md) | 完整 XDL SDK 1.6.12.1、配套 RPP 编译器、Python 3.13（已验证）、yaml-cpp、JPEG 和 PNG 开发库 | `dist/export/graphir-export` |
| [执行](run/README.md) | 驱动头文件 `rpp_drv_api.h` 和 `liburpp.so` | `dist/run/graphir-run` |

Ubuntu 20.04 上构建导图工具前，可用以下命令安装 SDK 之外的依赖。仅构建执行工具可跳过。

```bash
sudo apt-get install libyaml-cpp-dev libjpeg-dev libpng-dev libgl1 libglib2.0-0
python3.13 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r source/export/requirements.txt
```

## 构建后直接运行

按需选择一条命令。驱动默认安装在 `/usr/local/rpp`，其他位置可设置 `RPP_DRIVER_ROOT`。

```bash
./source/build.sh          # 两个工具
./source/build.sh export   # 仅导图
./source/build.sh run      # 仅执行
```

脚本在 `.work/build/` 下编译并运行测试，将工具安装到 `dist/`。编译时无需提供模型。接下来按[导出与执行指南](../README.md)运行即可。

## 可选的模型和设备测试

使用一次成功导图后保留在 `validation/` 中的适配模型和完整图执行测试。设备测试需要启动配套的 `rpp_server`，预热 2 次、执行 20 次后对照 `reference/` 核对有效输出。

```bash
FGT_TEST_MODEL="$PWD/output/yolo11s/validation/model.rpprt.onnx" ./source/build.sh export
GRAPHIR_TEST_VARIANT="$PWD/output/yolo11s/validation/graph/fused" ./source/build.sh run
```

如需压缩包，执行 `./source/package.sh`。脚本会构建工具、校验压缩包的文件清单和命令入口，并将压缩包和 `SHA256SUMS` 写入 `dist/archives/`。也可加 `export` 或 `run` 参数单独打包。
