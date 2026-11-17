# burn-examples

Small neural-network examples implemented with [Burn](https://burn.dev/) 0.22.1.

## Build

Burn 0.22.1 requires Rust 1.95 or newer. From the repository root, run:

```sh
cargo build --workspace
cargo test --workspace
```

## Bigram

A character-level Tiny Shakespeare language model. Put the dataset at `bigram/data/tinyshakespeare.txt`, then run:

```sh
cargo run -p bigram -- train
cargo run -p bigram -- generate
```

Training writes `bigram/model/config.json` and `bigram/model/model.bpk`. Generation produces 500 sampled characters after an initial space.

## Fashion-MNIST

The four uncompressed IDX files are included under `fashion_mnist/data/`.

```sh
cargo run -p fashion_mnist -- train
cargo run -p fashion_mnist -- inference
```

Training writes the model to `fashion_mnist/model/`; inference loads that model and predicts test item 100.

## YOLOv1

An experimental YOLOv1 model for Pascal VOC2007. Set `VOC2007_ROOT` in `yolo_v1/src/training.rs` to a local VOC2007 directory before training.

```sh
cargo run -p yolo_v1 -- train
cargo run -p yolo_v1 -- inference
cargo run -p yolo_v1 -- test
```

The `test` command performs a manual forward/backward smoke run with a synthetic object target. It checks the `[1, 30, 7, 7]` output shape, verifies that model-parameter gradients exist, and performs one AdamW update. Inference expects the sample files under `yolo_v1/data/` and a previously trained model.

This package remains experimental rather than a verified object detector; full VOC training and detection quality still require local data and manual evaluation.

## Metal on macOS

All three examples use CubeCL's Metal backend through `Device::metal(DeviceKind::DefaultDevice)`. LibTorch and its dynamic-library environment setup are no longer required. The first run may take longer while CubeCL compiles kernels and tunes them for the device; later runs can reuse those caches.
