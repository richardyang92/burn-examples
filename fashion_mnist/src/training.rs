use burn::{config::Config, data::dataloader::DataLoaderBuilder, lr_scheduler::constant::ConstantLr, module::Module, optim::AdamConfig, tensor::Device, train::{metric::{store::{Aggregate, Direction, Split}, AccuracyMetric, CpuMemory, CpuTemperature, CpuUse, LossMetric}, Learner, MetricEarlyStoppingStrategy, StoppingCondition, SupervisedTraining}};

use crate::{data::{FashionMNISTBatcher, FashionMNISTDataset}, model::ModelConfig};

#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: ModelConfig,
    pub optimizer: AdamConfig,
    #[config(default = 10)]
    pub num_epochs: usize,
    #[config(default = 64)]
    pub batch_size: usize,
    #[config(default = 4)]
    pub num_workers: usize,
    #[config(default = 42)]
    pub seed: u64,
    #[config(default = 1.0e-4)]
    pub learing_rate: f64,
}

pub fn train(artifact_dir: &str, config: TrainingConfig, device: Device) {
    std::fs::create_dir_all(artifact_dir).ok();
    config
        .save(format!("{artifact_dir}/config.json"))
        .expect("Config should be saved successfully");

    device.seed(config.seed);

    let dataloader_train = DataLoaderBuilder::new(FashionMNISTBatcher::new())
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .set_device(device.clone())
        .build(FashionMNISTDataset::train());

    let dataloader_test = DataLoaderBuilder::new(FashionMNISTBatcher::new())
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .set_device(device.clone())
        .build(FashionMNISTDataset::test());

    let learner = Learner::new(
        config.model.init(&device),
        config.optimizer.init(),
        ConstantLr::new(1e-4),
    );

    let training = SupervisedTraining::new(artifact_dir, dataloader_train, dataloader_test)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(CpuUse::new())
        .metric_valid_numeric(CpuUse::new())
        .metric_train_numeric(CpuMemory::new())
        .metric_valid_numeric(CpuMemory::new())
        .metric_train_numeric(CpuTemperature::new())
        .metric_valid_numeric(CpuTemperature::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_default_checkpointers()
        .early_stopping(MetricEarlyStoppingStrategy::new::<LossMetric>(
            &LossMetric::new(),
            Aggregate::Mean,
            Direction::Lowest,
            Split::Valid,
            StoppingCondition::NoImprovementSince { n_epochs: 1 },
        ))
        .num_epochs(config.num_epochs);

    let model_trained = training.launch(learner).model;
    model_trained
        .save_file(format!("{artifact_dir}/model"))
        .expect("Trained model should be saved successfully");
}
