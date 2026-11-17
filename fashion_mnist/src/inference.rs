use burn::{config::Config, data::{dataloader::batcher::Batcher, dataset::vision::MnistItem}, module::Module, tensor::Device};

use crate::{data::FashionMNISTBatcher, training::TrainingConfig};

pub fn infer(artifact_dir: &str, device: Device, item: MnistItem) {
    let config = TrainingConfig::load(format!("{artifact_dir}/config.json"))
        .expect("Config should exist for the model");
    let model = config
        .model
        .init(&device)
        .try_load_file(format!("{artifact_dir}/model"))
        .expect("Trained model should exist");

    let label = item.label;
    let batcher = FashionMNISTBatcher::new();
    let batch = batcher.batch(vec![item], &device);
    let output = model.forward(batch.images);
    let predicted = output.argmax(1).flatten::<1>(0, 1).into_scalar::<i64>();

    println!("Predicted {} Expected {}", predicted, label);
}
