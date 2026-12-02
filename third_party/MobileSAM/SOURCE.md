# MobileSAM ONNX assets

These unmodified ONNX files were exported and published by Acly from the
MobileSAM image encoder and the Segment Anything mask decoder. No PyTorch
runtime or upstream source code is included in the application.

- ONNX repository: https://huggingface.co/Acly/MobileSAM
- Fixed ONNX revision: `0d3b403339b4674a82493d5e97964dd78089ddc8`
- The original model card declares MIT; it is retained verbatim in
  `ONNX-MODEL-CARD.md`.
- MobileSAM upstream: https://github.com/ChaoningZhang/MobileSAM
- MobileSAM license revision: `f706ad9c4eb7f219c00d9050e46328518ffb65d2`
- The upstream Apache-2.0 license is retained in `LICENSE-MobileSAM.txt`.
- Segment Anything decoder: https://github.com/facebookresearch/segment-anything
- Segment Anything Apache-2.0 license is retained in `LICENSE-SAM.txt`.
- TinyViT encoder architecture: https://github.com/microsoft/Cream/tree/main/TinyViT
- TinyViT license is retained in `LICENSE-TinyViT.txt`.

The publisher verified file length and SHA256 against the pinned repository's
LFS metadata. The assets are distributed unchanged. Their original provenance
and license declarations are preserved here; conversion does not remove the
upstream terms. See the shipped model `manifest.json` for file hashes.
