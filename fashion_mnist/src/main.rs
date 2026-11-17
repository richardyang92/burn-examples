use std::env;

use burn::{
    data::dataset::Dataset,
    optim::AdamConfig,
    tensor::{Device, DeviceKind},
};

use crate::{data::FashionMNISTDataset, model::ModelConfig, training::TrainingConfig};

mod model;
mod data;
mod training;
mod inference;

fn main() {
    let args = env::args().collect::<Vec<String>>();

    let device = Device::metal(DeviceKind::DefaultDevice);

    if args[1].eq("train") {
        training::train(
            "./fashion_mnist/model",
            TrainingConfig::new(ModelConfig::new(10, 64 * 5 * 5), AdamConfig::new()),
            device.autodiff(),
        );
    } else {
        let dataset = FashionMNISTDataset::test();
        let item = dataset.get(100).unwrap();
        inference::infer("./fashion_mnist/model", device, item);
    }
}
