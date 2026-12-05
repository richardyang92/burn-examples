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

## GPT-2 QLoRA

An experimental QLoRA fine-tuning example for GPT-2 small (124M). It uses Burn's native `QLora` with Q4S block quantization and F32 LoRA adapters on the attention and MLP projection matrices. This is not a complete NF4/double-quantization/paged-optimizer implementation.

Download `config.json`, `model.safetensors`, and `tokenizer.json` from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) into `qlora_gpt2/data/gpt2/`. Put a Tiny Shakespeare text file at `qlora_gpt2/data/tinyshakespeare.txt`. These assets are not downloaded automatically.

```sh
cargo run -p qlora_gpt2 -- train
cargo run -p qlora_gpt2 -- generate "Once upon a time" 100
cargo run -p qlora_gpt2 -- test
```

Training writes `qlora_gpt2/model/config.json` and the adapter-only `adapter.bpk`. Generation reloads the original GPT-2 weights and that adapter, using a sliding context instead of a KV cache. The `test` command is a small, synthetic forward/backward smoke run and does not need external assets.

Burn dequantizes effective weights during training, so peak memory can substantially exceed the packed 4-bit weights and adapters. Defaults are one epoch, batch size 1, sequence length 128, LoRA rank 8, alpha 16, and AdamW with learning rate `1e-4`.

## GPU backends

The first three examples use CubeCL's Metal backend through `Device::metal(DeviceKind::DefaultDevice)`. `qlora_gpt2` uses Metal on macOS and Vulkan on other platforms. On Windows GNU, its build script disables linker section garbage collection to preserve CubeCL/PLIron registrations. LibTorch and its dynamic-library environment setup are no longer required. The first run may take longer while CubeCL compiles kernels and tunes them for the device; later runs can reuse those caches.
