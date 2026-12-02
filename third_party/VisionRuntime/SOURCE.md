# Bundled visual runtime notices

The following runtime dependencies come from the installed Windows Python 3.12
wheels in `.packaging/vision_deps`. License files and bundled library notices
are copied unchanged; package metadata is retained alongside each component.

| Component | Installed version | Declared main license | Source |
| --- | --- | --- | --- |
| NumPy | 2.5.4 | BSD-3-Clause, with bundled component licenses | https://github.com/numpy/numpy |
| Pillow | 13.0.0 | MIT-CMU, with bundled codec/library notices | https://github.com/python-pillow/Pillow |
| ONNX Runtime | 1.31.1 | MIT, with bundled third-party notices | https://github.com/microsoft/onnxruntime |
| opencv-python-headless | 5.0.0.93 | Apache-2.0; Python packaging has its own MIT license | https://github.com/opencv/opencv-python |
| FlatBuffers | 25.12.19 | Apache-2.0 | https://github.com/google/flatbuffers |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| protobuf | 7.36.2 | BSD-3-Clause | https://github.com/protocolbuffers/protobuf |

NumPy's complete `dist-info/licenses` tree includes the bundled math and SIMD
library notices. Pillow's complete wheel license includes bundled codecs and
fonts. ONNX Runtime's `ThirdPartyNotices.txt` and OpenCV's `LICENSE-3RD-PARTY.txt`
are included in full.

The FlatBuffers wheel includes Apache-2.0 copyright headers but no standalone
license file. `FlatBuffers/NOTICE.txt` preserves the existing header from its
`__init__.py`; `FlatBuffers/LICENSE.APACHE` is the unchanged Apache-2.0 text
already shipped in the installed packaging wheel. Its own package metadata
also records Apache-2.0.

The same files are included under `Contour-Offline/third_party/VisionRuntime`
in the offline program. Model provenance and model license files are retained
separately under `third_party/MobileSAM`.
