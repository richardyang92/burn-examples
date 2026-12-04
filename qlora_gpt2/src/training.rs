use std::fs;

use burn::{
    config::Config,
    data::dataloader::DataLoaderBuilder,
    module::Module,
    optim::AdamWConfig,
    tensor::Device,
    train::{Learner, SupervisedTraining, metric::{AccuracyMetric, LossMetric}},
};

use crate::{
    data::{Gpt2Batcher, Gpt2Dataset},
    model::{Gpt2Config, Gpt2Model},
    qlora::{self, QloraConfig},
    tokenizer::Gpt2Tokenizer,
    weights::load_pretrained,
};

#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: Gpt2Config,
    pub optimizer: AdamWConfig,
    pub qlora: QloraConfig,
    #[config(default = 1)]
    pub num_epochs: usize,
    #[config(default = 1)]
    pub batch_size: usize,
    #[config(default = 128)]
    pub block_size: usize,
    #[config(default = 2)]
    pub num_workers: usize,
    #[config(default = 42)]
    pub seed: u64,
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
}

pub fn prepare_model(
    config: &Gpt2Config,
    qlora_config: &QloraConfig,
    weights_path: &str,
    device: &Device,
) -> Gpt2Model {
    let mut model = config.init(device);
    load_pretrained(&mut model, weights_path);
    qlora::apply(model, qlora_config)
}

pub fn train(
    artifact_dir: &str,
    weights_path: &str,
    tokenizer_path: &str,
    dataset_path: &str,
    config: TrainingConfig,
    device: Device,
) {
    fs::create_dir_all(artifact_dir).expect("training artifact directory should be created");
    config
        .save(format!("{artifact_dir}/config.json"))
        .expect("training config should be saved");
    device.seed(config.seed);
    qlora::print_summary(&config.model, &config.qlora);

    let tokenizer = Gpt2Tokenizer::from_file(tokenizer_path);
    let text = fs::read_to_string(dataset_path)
        .unwrap_or_else(|error| panic!("failed to read training text {dataset_path}: {error}"));
    let tokens = tokenizer.encode(&text);
    let train_dataset = Gpt2Dataset::new(tokens.clone(), config.block_size, true);
    let valid_dataset = Gpt2Dataset::new(tokens, config.block_size, false);

    let dataloader_train = DataLoaderBuilder::new(Gpt2Batcher)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .set_device(device.clone())
        .build(train_dataset);
    let dataloader_valid = DataLoaderBuilder::new(Gpt2Batcher)
        .batch_size(config.batch_size)
        .num_workers(config.num_workers)
        .set_device(device.clone())
        .build(valid_dataset);

    let model = prepare_model(&config.model, &config.qlora, weights_path, &device);
    let learner = Learner::new(model, config.optimizer.init(), config.learning_rate);
    let result = SupervisedTraining::new(artifact_dir, dataloader_train, dataloader_valid)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_default_checkpointers()
        .num_epochs(config.num_epochs)
        .launch(learner);

    let adapter = result.model.into_record_group(qlora::adapter_group());
    assert!(!adapter.is_empty(), "trained LoRA adapter should not be empty");
    adapter
        .save(format!("{artifact_dir}/adapter.bpk"))
        .expect("trained LoRA adapter should be saved");
}
