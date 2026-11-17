use burn::{config::Config, data::dataloader::DataLoaderBuilder, module::Module, optim::AdamWConfig, tensor::Device, train::{metric::{store::{Aggregate, Direction, Split}, AccuracyMetric, CpuMemory, CpuUse, LossMetric}, Learner, MetricEarlyStoppingStrategy, StoppingCondition, SupervisedTraining}};

use crate::{data::{BigramBatcher, TinyShakespeareDataset}, model::BigramLanageModelConfig};

const TINY_SHAKESPEARE: &str = "bigram/data/tinyshakespeare.txt";
const TOKENIZER_VOCAB: &str = "bigram/data/tokenizer.txt";

#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: BigramLanageModelConfig,
    pub optimizer: AdamWConfig,
    #[config(default = 4)]
    pub num_epochs: usize,
    #[config(default = 64)]
    pub batch_size: usize,
    #[config(default = 8)]
    pub num_workers: usize,
    #[config(default = 42)]
    pub seed: u64,
    #[config(default = 1.0e-3)]
    pub learing_rate: f64,
}

pub fn train(artifact_dir: &str, config: TrainingConfig, device: Device) {
    std::fs::create_dir_all(artifact_dir).ok();
    config
        .save(format!("{artifact_dir}/config.json"))
        .expect("Config should be saved successfully");

    device.seed(config.seed);

    let dataloader_train = DataLoaderBuilder::new(BigramBatcher::new())
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .set_device(device.clone())
        .build(TinyShakespeareDataset::new(TINY_SHAKESPEARE, TOKENIZER_VOCAB, "train"));

    let dataloader_test = DataLoaderBuilder::new(BigramBatcher::new())
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .set_device(device.clone())
        .build(TinyShakespeareDataset::new(TINY_SHAKESPEARE, TOKENIZER_VOCAB, "val"));

    let learner = Learner::new(
        config.model.init(&device.clone().autodiff()),
        config.optimizer.init(),
        1e-4,
    );

    let result = SupervisedTraining::new(artifact_dir, dataloader_train, dataloader_test)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(CpuUse::new())
        .metric_valid_numeric(CpuUse::new())
        .metric_train_numeric(CpuMemory::new())
        .metric_valid_numeric(CpuMemory::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_default_checkpointers()
        .early_stopping(MetricEarlyStoppingStrategy::new(
            &LossMetric::new(),
            Aggregate::Mean,
            Direction::Lowest,
            Split::Valid,
            StoppingCondition::NoImprovementSince { n_epochs: 1 },
        ))
        .num_epochs(config.num_epochs)
        .launch(learner);

    result.model
        .save_file(format!("{artifact_dir}/model.bpk"))
        .expect("Trained model should be saved successfully");
}
