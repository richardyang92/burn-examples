use burn::{config::Config, data::dataloader::batcher::Batcher, module::Module, store::ModuleRecord, tensor::Device};

use crate::{data::{VocItem, YoloV1Batcher}, training::TrainingConfig};

pub fn infer(artifact_dir: &str, device: Device, item: VocItem) {
    let config = TrainingConfig::load(format!("{artifact_dir}/config.json"))
        .expect("Config should exist for the model");
    let record = ModuleRecord::load(format!("{artifact_dir}/model.bpk"))
        .expect("Trained model should exist");

    let model = config.model.init(&device).load_record(record);

    let label = item.clone().label;
    let batcher = YoloV1Batcher::new();
    let batch = batcher.batch(vec![item], &device);
    let output = model.forward(batch.images);

    let predicted = output.squeeze_dim::<3>(0).to_data().try_to_vec::<f32>()
        .expect("predictions should be convertible to f32");
    println!("Predicted {:?} Expected {:?}", predicted, label);
}
