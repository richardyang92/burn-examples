use std::env;

use burn::{
    optim::{AdamWConfig, GradientsParams},
    tensor::{DType, Device, DeviceKind, Int, Tensor},
};
use model::Gpt2Config;
use qlora::QloraConfig;
use training::TrainingConfig;

mod data;
mod inference;
mod model;
mod qlora;
mod tokenizer;
mod training;
mod weights;

const GPT2_CONFIG: &str = "qlora_gpt2/data/gpt2/config.json";
const GPT2_WEIGHTS: &str = "qlora_gpt2/data/gpt2/model.safetensors";
const GPT2_TOKENIZER: &str = "qlora_gpt2/data/gpt2/tokenizer.json";
const TRAINING_TEXT: &str = "qlora_gpt2/data/tinyshakespeare.txt";
const ARTIFACT_DIR: &str = "qlora_gpt2/model";

fn main() {
    #[cfg(target_os = "macos")]
    let device = Device::metal(DeviceKind::DefaultDevice);
    #[cfg(not(target_os = "macos"))]
    let device = Device::vulkan(DeviceKind::DefaultDevice);
    let args = env::args().collect::<Vec<_>>();
    match args.get(1).map(String::as_str) {
        Some("train") => {
            let model = Gpt2Config::from_pretrained_file(GPT2_CONFIG);
            training::train(
                ARTIFACT_DIR,
                GPT2_WEIGHTS,
                GPT2_TOKENIZER,
                TRAINING_TEXT,
                TrainingConfig::new(model, AdamWConfig::new(), QloraConfig::new()),
                device.autodiff(),
            );
        }
        Some("generate") => {
            let prompt = args.get(2).map(String::as_str).unwrap_or("Once upon a time");
            let max_new_tokens = args
                .get(3)
                .map(|value| value.parse().expect("max_new_tokens should be an integer"))
                .unwrap_or(100);
            inference::generate(
                ARTIFACT_DIR,
                GPT2_WEIGHTS,
                GPT2_TOKENIZER,
                device,
                prompt,
                max_new_tokens,
                1.0,
            );
        }
        Some("test") => smoke_test(device.autodiff()),
        _ => eprintln!(
            "usage: cargo run -p qlora_gpt2 -- train | generate [prompt] [max_new_tokens] | test"
        ),
    }
}

fn smoke_test(device: Device) {
    let config = Gpt2Config::new()
        .with_vocab_size(128)
        .with_n_positions(16)
        .with_n_embd(64)
        .with_n_layer(2)
        .with_n_head(4)
        .with_d_ff(256);
    let model = qlora::apply(config.init(&device), &QloraConfig::new());
    let weight = &model.h[0].attn.c_attn.weight;
    assert!(matches!(weight.base().dtype(), DType::QFloat(_)));

    let inputs = Tensor::<2, Int>::from_ints(
        [[1, 2, 3, 4, 5, 6, 7, 8]],
        &device,
    );
    let targets = Tensor::<2, Int>::from_ints(
        [[2, 3, 4, 5, 6, 7, 8, 9]],
        &device,
    );
    let item = model.forward_classification(inputs.clone(), targets.clone());
    assert_eq!(item.output.dims(), [8, 128]);
    let loss_before = item.loss.clone().into_data().try_into_vec_as::<f32>().unwrap()[0];
    let gradients = item.loss.backward();
    let adapter = weight.adapter().expect("c_attn should have a LoRA adapter");
    assert!(weight.base().grad(&gradients).is_none());
    assert!(adapter.a.val().grad(&gradients).is_some());
    assert!(adapter.b.val().grad(&gradients).is_some());

    let gradients = GradientsParams::from_grads(gradients, &model);
    assert_eq!(gradients.len(), config.n_layer * 8);
    let mut optimizer = AdamWConfig::new().init();
    let model = optimizer.step(1.0e-4, model, gradients);
    let item = model.forward_classification(inputs, targets);
    let loss_after = item.loss.into_data().try_into_vec_as::<f32>().unwrap()[0];
    assert!(loss_before.is_finite() && loss_after.is_finite());
    println!("QLoRA smoke loss: {loss_before} -> {loss_after}");
}
