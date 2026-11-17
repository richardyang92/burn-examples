
use std::env;

use burn::{optim::AdamWConfig, tensor::{Device, DeviceKind, Distribution, Tensor}};
use data::{ItemLoader, VocItem, VocItemLoader};
use training::TrainingConfig;

use crate::model::YoloV1Config;


mod model;
mod data;
mod training;
mod inference;

fn main() {
    unsafe { backtrace_on_stack_overflow::enable() };
    let device = Device::metal(DeviceKind::DefaultDevice);
    let args = env::args().collect::<Vec<String>>();
    if args[1].eq("train") {
        training::train(
            "./yolo_v1/model",
            TrainingConfig::new(YoloV1Config::new(7, 2), AdamWConfig::new()),
            device.autodiff(),
        );
    } else if args[1].eq("inference") {
        let data_loader = VocItemLoader {
            image_path: String::from("./yolo_v1/data/JPEGImages/009961.jpg"),
            label_path: String::from("./yolo_v1/data/Annotations/009961.xml"),
        };

        let voc_item = VocItem {
            image: data_loader.load_image().unwrap(),
            label: data_loader.load_lable().unwrap(),
        };

        inference::infer("./yolo_v1/model", device, voc_item);
    } else if args[1].eq("test") {
        let device = device.autodiff();
        let input = Tensor::<4>::random([1, 3, 448, 448], Distribution::Bernoulli(0.6), &device);
        let mut target_data = vec![0.0; 30 * 7 * 7];
        for box_offset in [0, 5 * 7 * 7] {
            target_data[box_offset] = 0.5;
            target_data[box_offset + 7 * 7] = 0.5;
            target_data[box_offset + 2 * 7 * 7] = 0.25;
            target_data[box_offset + 3 * 7 * 7] = 0.25;
            target_data[box_offset + 4 * 7 * 7] = 1.0;
        }
        target_data[10 * 7 * 7] = 1.0;
        let targets = Tensor::<1>::from_floats(target_data.as_slice(), &device)
            .reshape([1, 30, 7, 7]);

        let yolo_v1 = YoloV1Config::new(7, 2).init(&device);
        let item = yolo_v1.forward_regression(input.clone(), targets.clone());
        println!("output: {:?}", item.output.dims());
        let loss_before = item.loss.clone().to_data().try_to_vec::<f32>().unwrap()[0];

        let gradients = burn::optim::GradientsParams::from_grads(item.loss.backward(), &yolo_v1);
        println!("parameter gradients: {}", gradients.len());
        assert!(!gradients.is_empty(), "loss is not connected to model parameters");

        let mut optimizer = AdamWConfig::new().init();
        let yolo_v1 = burn::optim::ModuleOptimizer::step(
            &mut optimizer,
            0.001,
            yolo_v1,
            gradients,
        );
        let item = yolo_v1.forward_regression(input, targets);
        let loss_after = item.loss.to_data().try_to_vec::<f32>().unwrap()[0];
        println!("loss before update: {loss_before}, after update: {loss_after}");
        assert!(loss_before.is_finite() && loss_after.is_finite());
    }
}
