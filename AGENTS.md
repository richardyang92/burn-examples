# burn-examples

## Project overview

`burn-examples` is a collection of small, experimental neural-network programs implemented in Rust with the Burn deep-learning framework. It is a Cargo workspace containing four independent binary packages:

- `bigram`: a character-level Tiny Shakespeare language model.
- `fashion_mnist`: a convolutional classifier for Fashion-MNIST.
- `yolo_v1`: an experimental YOLOv1 object-detection model for Pascal VOC data.
- `qlora_gpt2`: a GPT-2 small causal-language-model fine-tuning example using Burn's native QLoRA.

All packages use Rust edition 2021 and Burn `0.22.1`. Burn 0.22.1 requires Rust 1.95 or newer. The project is intended for local training and inference, not as a library or network service. The repository is MIT licensed.

The root `Cargo.toml` is a virtual workspace manifest using resolver 2. Dependencies are declared separately in each member's `Cargo.toml`; there are no shared workspace dependencies. `Cargo.lock` is intentionally ignored by the root `.gitignore`.

## Workspace layout

```text
Cargo.toml                  Workspace member list and resolver
README.md                   Run instructions and historical results
.github/workflows/rust.yml  GitHub Actions build and test workflow
bigram/
  Cargo.toml
  src/main.rs               Device selection and train/generate dispatch
  src/data.rs               Tiny Shakespeare dataset and tensor batcher
  src/tokenizer.rs          Character vocabulary creation and encode/decode
  src/model.rs              Embedding/linear model and classification loss
  src/training.rs           Learner configuration and model persistence
  src/inference.rs          Autoregressive character generation
fashion_mnist/
  Cargo.toml
  data/                     Tracked, uncompressed Fashion-MNIST IDX files
  src/main.rs               Device selection and train/inference dispatch
  src/data.rs               IDX parser, in-memory dataset, and batcher
  src/model.rs              CNN and cross-entropy loss
  src/training.rs           Learner configuration and model persistence
  src/inference.rs          Prediction for one test image
yolo_v1/
  Cargo.toml
  src/main.rs               Device selection and train/inference/test dispatch
  src/data.rs               VOC XML/image loading, labels, and batcher
  src/model.rs              YOLO network, custom loss, and train/inference steps
  src/training.rs           VOC split, learner configuration, and persistence
  src/inference.rs          Raw prediction output for one VOC item
qlora_gpt2/
  Cargo.toml
  build.rs                  Windows GNU linker compatibility for CubeCL/PLIron registrations
  src/main.rs               Device selection, train/generate dispatch, and QLoRA smoke run
  src/data.rs               Fixed-length causal language-model windows and batcher
  src/tokenizer.rs          GPT-2 BPE loading and encode/decode
  src/model.rs              GPT-2 blocks, fused causal attention, loss, and train/inference steps
  src/weights.rs            Hugging Face SafeTensors path mapping and strict loading
  src/qlora.rs              Target parameter groups, Q4S quantization, and LoRA configuration
  src/training.rs           Learner configuration and adapter-only persistence
  src/inference.rs          Adapter reload and sliding-context autoregressive generation
```

Each package has only a `src/main.rs` binary target; there are no library targets or shared internal crates. The common module boundary is:

1. `main.rs` selects the runtime Burn device and dispatches CLI arguments.
2. `data.rs` implements Burn `Dataset` and `Batcher` types.
3. `model.rs` defines Burn `Config`/`Module` types, forward passes, losses, and `TrainStep`/`InferenceStep` implementations.
4. `training.rs` builds data loaders and a Burn `Learner`, then saves configuration and model records.
5. `inference.rs` reloads those records and runs the model.

## Technology stack and runtime architecture

Burn 0.22 uses runtime devices and backend-erased tensors. `Tensor<D>` and neural-network modules no longer have the `B: Backend` generic used by Burn 0.12. Automatic differentiation is selected with `Device::autodiff()` for training.

| Package | Burn device | Other important dependencies |
| --- | --- | --- |
| `bigram` | `Device::metal(DeviceKind::DefaultDevice)` | `derive-new`, `rand`, `rayon` |
| `fashion_mnist` | `Device::metal(DeviceKind::DefaultDevice)` | `dirs`, `serde` |
| `yolo_v1` | `Device::metal(DeviceKind::DefaultDevice)` | `derive-new`, `image`, `rand`, `xml`, `libm`, `backtrace-on-stack-overflow` |
| `qlora_gpt2` | `Device::metal(DeviceKind::DefaultDevice)` on macOS; `Device::vulkan(DeviceKind::DefaultDevice)` elsewhere | `tokenizers` (with `fancy-regex`), `rand`, `serde_json` |

All packages use CubeCL's Metal backend on macOS. The original three packages enable Burn's `train`, `vision`, `metrics`, and `metal` features; `qlora_gpt2` uses `train`, `metrics`, `metal`, `vulkan`, and `store` without `vision`, selecting Vulkan on non-macOS platforms. LibTorch is no longer used. The first run may include CubeCL kernel compilation and autotuning, with caches reused by later runs.

All programs are one-shot command-line applications. Training and inference are local operations with dataset and artifact paths resolved relative to the workspace root unless an absolute path is hard-coded. Run the commands below from the repository root, not from a member directory.

## Build and run commands

Build the entire workspace or one package:

```sh
cargo build --workspace
cargo build -p bigram
cargo build -p fashion_mnist
cargo build -p yolo_v1
cargo build -p qlora_gpt2
```

### Bigram

```sh
cargo run -p bigram -- train
cargo run -p bigram -- generate
```

Training reads `bigram/data/tinyshakespeare.txt` and writes to `bigram/model/`. That dataset is not tracked or downloaded automatically. `bigram/data/tokenizer.txt` is generated from the dataset when absent, so its parent directory must exist. Generation requires the saved `bigram/model/config.json` and `model.bpk`, starts from a single space, and emits 500 sampled characters.

The model uses a context length of 8, a vocabulary size configured as 65, and an embedding dimension of 130. Defaults are 4 epochs, batch size 64, 8 data-loader workers, and seed 42. The optimizer is AdamW. `TrainingConfig::learing_rate` remains unused: `Learner::new` receives a literal `1e-4`.

### Fashion-MNIST

```sh
cargo run -p fashion_mnist -- train
cargo run -p fashion_mnist -- inference
```

Training reads the four uncompressed IDX files already tracked under `fashion_mnist/data/` and writes to `fashion_mnist/model/`. Inference uses the same model directory and predicts test item 100.

The CNN has three convolution/batch-normalization stages, ReLU activations, two pooling stages, and a 10-class linear output. Both pooling layers explicitly use stride 1 to preserve the original tensor shapes under Burn 0.22. Defaults are 10 epochs, batch size 64, 4 data-loader workers, and seed 42. The optimizer is Adam. The configured `learing_rate` remains unused and the learner receives a literal `1e-4`.

### YOLOv1

```sh
cargo run -p yolo_v1 -- train
cargo run -p yolo_v1 -- inference
cargo run -p yolo_v1 -- test
```

The `test` subcommand is a manual forward/backward smoke run, not a Rust unit test. It uses a random `[1, 3, 448, 448]` tensor and a synthetic one-object target, checks the `[1, 30, 7, 7]` output shape and model-parameter gradients, then performs one AdamW update on the Metal autodiff device.

The network accepts 448×448 RGB images normalized to `[0, 1]` and produces sigmoid-constrained `[batch, 30, 7, 7]` output: two bounding-box predictions plus 20 Pascal VOC class values per grid cell. `data.rs` parses VOC XML, resizes images, constructs labels, and batches tensors. `model.rs` contains the convolutional network, leaky ReLU, custom YOLO loss, and regression output adapter.

Training defaults are 10 epochs, batch size 32, 8 workers, seed 35, and AdamW with learning rate `0.001`. Validation early stopping waits for 3 epochs without improvement. `VOC2007_ROOT` in `yolo_v1/src/training.rs` is currently the user-specific absolute path `/Users/yangyang/Downloads/VOCdevkit 2/VOC2007`; update it to a local VOC2007 directory containing `JPEGImages/` and `Annotations/` before training. Inference is also hard-coded to sample `009961.jpg` and `009961.xml` under `yolo_v1/data/`.

The YOLO loss uses tensor operations and returns a batch-mean scalar; only the IoU comparison used to choose the responsible box is detached. The smoke run verifies backward propagation and one optimizer step, but full VOC convergence and detection quality remain manual checks. Treat this package as experimental code rather than a verified detector.

### GPT-2 QLoRA

```sh
cargo run -p qlora_gpt2 -- train
cargo run -p qlora_gpt2 -- generate "Once upon a time" 100
cargo run -p qlora_gpt2 -- test
```

Training reads `qlora_gpt2/data/tinyshakespeare.txt` and GPT-2 small `config.json`, `model.safetensors`, and `tokenizer.json` under `qlora_gpt2/data/gpt2/`. These assets are not tracked or downloaded automatically; obtain the GPT-2 files from `https://huggingface.co/openai-community/gpt2`. Generation additionally requires `qlora_gpt2/model/config.json` and `adapter.bpk`.

The custom GPT-2 model preserves Hugging Face's fused `c_attn`, pre-LayerNorm blocks, approximate GELU, and token-embedding/output-weight tying. `weights.rs` strips the optional `transformer.` prefix, maps LayerNorm `weight/bias` to Burn's `gamma/beta`, and accepts the fixed attention-mask buffers shipped in Hugging Face SafeTensors as expected unused tensors; filtering uses remapped Burn paths because SafeTensors filtering happens after remapping. GPT-2 Conv1D matrices already use Burn Linear's `[in, out]` layout and are not transposed.

Burn's native `QLora` freezes all base parameters and attaches F32 LoRA A/B factors to `c_attn`, both `c_proj` matrices, and `c_fc` in every block. Those target base matrices use Q4S MinMax quantization with block size 64 and F16 scales; other parameters remain unquantized. This is not a full NF4, double-quantization, or paged-optimizer implementation. Defaults are 1 epoch, batch size 1, sequence length 128, 2 workers, seed 42, LoRA rank 8/alpha 16, and AdamW with the configured learning rate `1e-4`.

Only final `.lora.a/.lora.b` tensors are saved to `adapter.bpk`; inference rebuilds the quantized base from the original SafeTensors before partially loading the adapter. Generation recomputes a sliding `n_positions` context without a KV cache. The `test` subcommand uses a tiny random model to check quantization, adapter-only gradients, and one optimizer step without external assets. Burn still constructs dense effective weights during training, so peak memory can substantially exceed the packed weights and adapters. Full convergence and generation quality remain manual checks on a machine with the external assets.

## Model persistence

Burn 0.22 replaces the old `CompactRecorder` flow with Burnpack records. Final models, adapters, and checkpoints use `.bpk` files rather than the old `.mpk` files. Inference requires both the training `config.json` and the final model record, except QLoRA generation uses the config, adapter record, and original pretrained SafeTensors. Old saved models are not compatible with the new record format and must be retrained.

## Tests, checks, and CI

Run the same basic checks as CI:

```sh
cargo build --verbose
cargo test --verbose
```

Package-scoped commands are useful during development:

```sh
cargo test -p bigram
cargo test -p fashion_mnist
cargo test -p yolo_v1
cargo test -p qlora_gpt2
```

There are currently no `#[test]` functions, `#[cfg(test)]` modules, or integration-test directories. Thus `cargo test` primarily verifies compilation and runs empty test harnesses. For new tests, prefer deterministic parser, label, batching, and tensor-shape coverage that does not require external datasets or a Metal device, so it can run in GitHub Actions. Full training and generation/inference remain manual checks.

`.github/workflows/rust.yml` runs on pushes and pull requests targeting `main` on `ubuntu-latest`. It checks out the repository and runs only `cargo build --verbose` followed by `cargo test --verbose`. There is no formatting, Clippy, code-coverage, or deployment job. No `rustfmt.toml` or Clippy configuration is present. `qlora_gpt2/build.rs` disables section garbage collection only for Windows GNU targets so the linker preserves CubeCL/PLIron's `linkme` registrations; no other custom build scripts are present.

When available locally, additional non-CI checks are:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets
```

Avoid unrelated whole-workspace reformatting when making a focused change.

## Development conventions

- Follow Rust 2021 and the Burn 0.22.1 APIs; do not copy examples based on the pre-0.22 generic backend API.
- Preserve the per-package module layout. Concrete runtime device selection belongs in `main.rs`; model and data code accepts `Device` values.
- Model initialization uses `#[derive(Config)]`, modules use `#[derive(Module)]`, and training and validation share the forward/loss path through `TrainStep` and `InferenceStep`.
- Saved inference models need both the training `config.json` and the `.bpk` model record. Keep model architecture and record loading synchronized when changing a model; QLoRA additionally needs the original pretrained SafeTensors because its `.bpk` contains only adapters.
- Match the local file's existing constructor style: `derive-new` is used in Bigram and YOLO, while Fashion-MNIST and QLoRA GPT-2 use manual constructors.
- Existing public names contain established misspellings such as `BigramLanageModelConfig`, `learing_rate`, and `load_lable`. Rename them only deliberately, and consider saved-config compatibility when changing serialized field names.
- CLI parsing is manual and expects an argument in every package. Error handling uses many `unwrap`/`expect` calls, consistent with experimental example code.
- No formatter or linter policy is configured. Match surrounding code and avoid mixing broad style cleanup with behavioral changes.

## Data, artifacts, and security considerations

- Root ignore rules exclude `target/`, `Cargo.lock`, `**/model`, `**/data`, and `yolo_v1/voc/`. The Fashion-MNIST IDX files and some `.DS_Store` files are already tracked and remain tracked despite those patterns.
- Training creates model directories containing saved configuration, learner checkpoints/metrics, and final model or adapter records. Do not commit generated training artifacts or local datasets without an explicit decision.
- Bigram, YOLO, and QLoRA GPT-2 require data not supplied by the repository. Do not invent download steps or paths; use the exact paths described above and adjust hard-coded configuration where necessary.
- YOLO's absolute VOC path and inference sample path are machine-specific. Avoid adding further personal paths or local credentials to source control.
- The project has no authentication, server, deployment configuration, or secret-management code. Its parsers consume local text, IDX, image, and XML files and often panic on malformed or missing input; validate untrusted data externally before using these examples in a broader application.

## Deployment and release process

There is no deployment, packaging, release automation, Docker configuration, or publish step. The deliverables are locally built Cargo binaries and locally generated model artifacts. Changes are validated through the GitHub Actions build/test workflow on `main` pushes and pull requests.
