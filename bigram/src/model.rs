use burn::{config::Config, module::Module, nn::{loss::CrossEntropyLossConfig, Embedding, EmbeddingConfig, Linear, LinearConfig}, store::ModuleRecord, tensor::{Device, Int, Tensor}, train::{ClassificationOutput, InferenceStep, TrainOutput, TrainStep}};


use crate::data::BigramBatch;

#[derive(Config, Debug)]
pub struct BigramLanageModelConfig {
    #[config(default = 65)]
    vocab_size: usize,
    #[config(default = 130)]
    d_model: usize,
}

impl BigramLanageModelConfig {
    pub fn init(&self, device: &Device) -> BigramLanageModel {
        BigramLanageModel {
            embedding: EmbeddingConfig::new(self.vocab_size, self.d_model).init(device),
            linear: LinearConfig::new(self.d_model, self.vocab_size).init(device),
        }
    }

    pub fn init_with(&self, record: ModuleRecord, device: &Device) -> BigramLanageModel {
        self.init(device).load_record(record)
    }
}

#[derive(Module, Debug)]
pub struct BigramLanageModel {
    embedding: Embedding,
    linear: Linear,
}

impl BigramLanageModel {
    pub fn forward(&self, input: Tensor<2, Int>) -> Tensor<3> {
        let x = self.embedding.forward(input);
        self.linear.forward(x)
    }

    pub fn forward_classification(&self, input: Tensor<2, Int>, targets: Tensor<2, Int>) -> ClassificationOutput {
        let output = self.forward(input);
        let [b, t, c] = output.dims();
        let [b_prim, t_prim] = targets.dims();
        let output = output.reshape([b * t, c]);
        let targets = targets.reshape([b_prim * t_prim]);
        let loss = CrossEntropyLossConfig::new()
            .init(&output.device())
            .forward(output.clone(), targets.clone());
        ClassificationOutput::new(loss, output, targets)
    }
}

impl TrainStep for BigramLanageModel {
    type Input = BigramBatch;
    type Output = ClassificationOutput;

    fn step(&self, batch: BigramBatch) -> TrainOutput<ClassificationOutput> {
        let item = self.forward_classification(batch.inputs, batch.targets);

        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl InferenceStep for BigramLanageModel {
    type Input = BigramBatch;
    type Output = ClassificationOutput;

    fn step(&self, batch: BigramBatch) -> ClassificationOutput {
        self.forward_classification(batch.inputs, batch.targets)
    }
}
