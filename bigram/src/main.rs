use std::env;

use burn::{optim::AdamWConfig, tensor::{Device, DeviceKind}};
use model::BigramLanageModelConfig;
use training::TrainingConfig;

mod tokenizer;
mod model;
mod data;
mod training;
mod inference;

fn main() {
    let device = Device::metal(DeviceKind::DefaultDevice);
    let args: Vec<String> = env::args().collect();
    if args[1].eq("train") {
        training::train(
            "./bigram/model",
            TrainingConfig::new(BigramLanageModelConfig::new(), AdamWConfig::new()),
            device,
        );
    } else if args[1].eq("generate") {
        inference::generate("./bigram/model", device, " ", 500);
    }
}
