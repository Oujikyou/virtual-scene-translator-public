# 第三方许可说明

完整离线版包含 Ollama 便携引擎、Qwen3-VL-4B-Instruct 模型及 Python 运行环境。

- Ollama：MIT License，Copyright (c) Ollama。官方来源：https://github.com/ollama/ollama/blob/main/LICENSE 。
- Qwen3-VL-4B-Instruct：Apache License 2.0。官方项目来源：https://github.com/QwenLM/Qwen3-VL/blob/main/LICENSE 。本版使用 Ollama 仓库 qwen3-vl:4b-instruct 的量化文件。
- Python：PSF 许可及随 Python LICENSE.txt 附带的第三方说明。
- PyInstaller：GPL 及允许分发冻结应用的 bootloader exception，正文保留在 PYINSTALLER_COPYING.txt。
- MobileSAM ONNX：来自 Acly/MobileSAM 固定版本，模型卡 MIT 与上游 Apache 2.0、SAM/TinyViT 来源声明一并保留于 third_party/MobileSAM。详见该目录 SOURCE.md 与 manifest.json。
- NumPy、Pillow、ONNX Runtime、OpenCV 及随包依赖：许可和来源保留于 third_party/VisionRuntime；OpenCV wheel 同时保留其内附的第三方声明。

许可正文在 third_party。官方引擎原 ZIP 中所有文件完整保留，包括其依赖与许可声明。再分发需保留这些版权、许可和适用 NOTICE。此说明不授予商标权，也没有指定本工具自身代码的对外许可。
# Depth Anything V2 Small

新增离线相对深度资源为 Depth Anything V2 Small，Apache-2.0。发行资源 `.local_ai/depth-models/` 保留 LICENSE、MODEL_CARD、preprocessor_config 与 manifest。使用固定 ONNX revision `4472b7362082ad9968fee890ca0f1e5aca36b93d`，模型 SHA256 `afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c`。来源与校验细节见 docs/DEPTH_EVIDENCE.md。输出为相对深度，非真实距离。

