use burn::{
    config::Config,
    module::Module,
    nn::{
        Dropout, DropoutConfig, Embedding, EmbeddingConfig, Gelu, LayerNorm, LayerNormConfig,
        Linear, LinearConfig, attention::generate_autoregressive_mask,
        loss::CrossEntropyLossConfig,
    },
    tensor::{Device, Int, Tensor, activation::softmax},
    train::{ClassificationOutput, InferenceStep, TrainOutput, TrainStep},
};

use crate::data::Gpt2Batch;

#[derive(Config, Debug)]
pub struct Gpt2Config {
    #[config(default = 50257)]
    pub vocab_size: usize,
    #[config(default = 1024)]
    pub n_positions: usize,
    #[config(default = 768)]
    pub n_embd: usize,
    #[config(default = 12)]
    pub n_layer: usize,
    #[config(default = 12)]
    pub n_head: usize,
    #[config(default = 3072)]
    pub d_ff: usize,
    #[config(default = 0.0)]
    pub dropout: f64,
}

#[derive(burn::serde::Deserialize)]
#[serde(crate = "burn::serde")]
struct Gpt2PretrainedConfig {
    vocab_size: usize,
    n_positions: usize,
    n_embd: usize,
    n_layer: usize,
    n_head: usize,
    d_ff: Option<usize>,
    dropout: Option<f64>,
}

impl Gpt2Config {
    pub fn from_pretrained_file(path: &str) -> Self {
        let content = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("failed to read GPT-2 config {path}: {error}"));
        let pretrained: Gpt2PretrainedConfig = serde_json::from_str(&content)
            .unwrap_or_else(|error| panic!("failed to parse GPT-2 config {path}: {error}"));
        let d_ff = pretrained.d_ff.unwrap_or(4 * pretrained.n_embd);
        let mut config = Self::new()
            .with_vocab_size(pretrained.vocab_size)
            .with_n_positions(pretrained.n_positions)
            .with_n_embd(pretrained.n_embd)
            .with_n_layer(pretrained.n_layer)
            .with_n_head(pretrained.n_head)
            .with_d_ff(d_ff);
        if let Some(dropout) = pretrained.dropout {
            config = config.with_dropout(dropout);
        }
        config
    }

    pub fn init(&self, device: &Device) -> Gpt2Model {
        assert_eq!(self.n_embd % self.n_head, 0);
        assert!(self.n_layer > 0);
        assert!(self.n_positions > 0);

        Gpt2Model {
            wte: EmbeddingConfig::new(self.vocab_size, self.n_embd).init(device),
            wpe: EmbeddingConfig::new(self.n_positions, self.n_embd).init(device),
            h: (0..self.n_layer)
                .map(|_| Gpt2BlockConfig::new(self).init(device))
                .collect(),
            ln_f: LayerNormConfig::new(self.n_embd).init(device),
            dropout: DropoutConfig::new(self.dropout).init(),
            n_positions: self.n_positions,
            n_layer: self.n_layer,
        }
    }
}

#[derive(Module, Debug)]
pub struct Gpt2Model {
    pub wte: Embedding,
    pub wpe: Embedding,
    pub h: Vec<Gpt2Block>,
    pub ln_f: LayerNorm,
    dropout: Dropout,
    pub n_positions: usize,
    pub n_layer: usize,
}

struct Gpt2BlockConfig<'a> {
    config: &'a Gpt2Config,
}

impl<'a> Gpt2BlockConfig<'a> {
    fn new(config: &'a Gpt2Config) -> Self {
        Self { config }
    }

    fn init(&self, device: &Device) -> Gpt2Block {
        let config = self.config;
        Gpt2Block {
            ln_1: LayerNormConfig::new(config.n_embd).init(device),
            attn: Gpt2Attention {
                c_attn: LinearConfig::new(config.n_embd, 3 * config.n_embd).init(device),
                c_proj: LinearConfig::new(config.n_embd, config.n_embd).init(device),
                attn_dropout: DropoutConfig::new(config.dropout).init(),
                resid_dropout: DropoutConfig::new(config.dropout).init(),
                n_head: config.n_head,
                d_head: config.n_embd / config.n_head,
            },
            ln_2: LayerNormConfig::new(config.n_embd).init(device),
            mlp: Gpt2Mlp {
                c_fc: LinearConfig::new(config.n_embd, config.d_ff).init(device),
                c_proj: LinearConfig::new(config.d_ff, config.n_embd).init(device),
                activation: Gelu::new_approximate(),
                dropout: DropoutConfig::new(config.dropout).init(),
            },
        }
    }
}

#[derive(Module, Debug)]
pub struct Gpt2Block {
    pub ln_1: LayerNorm,
    pub attn: Gpt2Attention,
    pub ln_2: LayerNorm,
    pub mlp: Gpt2Mlp,
}

impl Gpt2Block {
    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let input = input.clone() + self.attn.forward(self.ln_1.forward(input));
        input.clone() + self.mlp.forward(self.ln_2.forward(input))
    }
}

#[derive(Module, Debug)]
pub struct Gpt2Attention {
    pub c_attn: Linear,
    pub c_proj: Linear,
    attn_dropout: Dropout,
    resid_dropout: Dropout,
    n_head: usize,
    d_head: usize,
}

impl Gpt2Attention {
    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let [batch_size, seq_len, d_model] = input.dims();
        let qkv = self.c_attn.forward(input);
        let query = qkv
            .clone()
            .slice([0..batch_size, 0..seq_len, 0..d_model])
            .reshape([batch_size, seq_len, self.n_head, self.d_head])
            .swap_dims(1, 2);
        let key = qkv
            .clone()
            .slice([0..batch_size, 0..seq_len, d_model..2 * d_model])
            .reshape([batch_size, seq_len, self.n_head, self.d_head])
            .swap_dims(1, 2);
        let value = qkv
            .slice([0..batch_size, 0..seq_len, 2 * d_model..3 * d_model])
            .reshape([batch_size, seq_len, self.n_head, self.d_head])
            .swap_dims(1, 2);

        let scores = query
            .matmul(key.transpose())
            .div_scalar((self.d_head as f32).sqrt());
        let mask = generate_autoregressive_mask(batch_size, seq_len, &scores.device())
            .reshape([batch_size, 1, seq_len, seq_len]);
        let weights = softmax(scores.mask_fill(mask, f32::NEG_INFINITY), 3);
        let context = self
            .attn_dropout
            .forward(weights)
            .matmul(value)
            .swap_dims(1, 2)
            .reshape([batch_size, seq_len, d_model]);
        self.resid_dropout.forward(self.c_proj.forward(context))
    }
}

#[derive(Module, Debug)]
pub struct Gpt2Mlp {
    pub c_fc: Linear,
    pub c_proj: Linear,
    activation: Gelu,
    dropout: Dropout,
}

impl Gpt2Mlp {
    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let hidden = self.activation.forward(self.c_fc.forward(input));
        self.dropout.forward(self.c_proj.forward(hidden))
    }
}

impl Gpt2Model {
    pub fn forward(&self, input: Tensor<2, Int>) -> Tensor<3> {
        let [batch_size, seq_len] = input.dims();
        assert!(
            seq_len <= self.n_positions,
            "sequence length {seq_len} exceeds GPT-2 context length {}",
            self.n_positions
        );

        let device = input.device();
        let positions = Tensor::<1, Int>::arange(0..seq_len as i64, &device)
            .reshape([1, seq_len])
            .expand([batch_size, seq_len]);
        let mut hidden = self.dropout.forward(
            self.wte.forward(input) + self.wpe.forward(positions),
        );
        for block in &self.h {
            hidden = block.forward(hidden);
        }
        let hidden = self.ln_f.forward(hidden);
        hidden
            .reshape([batch_size * seq_len, self.wte.weight.dims()[1]])
            .matmul(self.wte.weight.val().transpose())
            .reshape([batch_size, seq_len, self.wte.weight.dims()[0]])
    }

    pub fn forward_classification(
        &self,
        inputs: Tensor<2, Int>,
        targets: Tensor<2, Int>,
    ) -> ClassificationOutput {
        let logits = self.forward(inputs);
        let [batch_size, seq_len, vocab_size] = logits.dims();
        let output = logits.reshape([batch_size * seq_len, vocab_size]);
        let targets = targets.reshape([batch_size * seq_len]);
        let loss = CrossEntropyLossConfig::new()
            .init(&output.device())
            .forward(output.clone(), targets.clone());
        ClassificationOutput::new(loss, output, targets)
    }
}

impl TrainStep for Gpt2Model {
    type Input = Gpt2Batch;
    type Output = ClassificationOutput;

    fn step(&self, batch: Gpt2Batch) -> TrainOutput<ClassificationOutput> {
        let item = self.forward_classification(batch.inputs, batch.targets);
        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl InferenceStep for Gpt2Model {
    type Input = Gpt2Batch;
    type Output = ClassificationOutput;

    fn step(&self, batch: Gpt2Batch) -> ClassificationOutput {
        self.forward_classification(batch.inputs, batch.targets)
    }
}
