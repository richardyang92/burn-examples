use burn::{
    config::Config,
    module::Module,
    store::ModuleRecord,
    tensor::{Device, Int, Tensor, activation::softmax},
};
use rand::Rng;

use crate::{training::{TrainingConfig, prepare_model}, tokenizer::Gpt2Tokenizer};

pub fn generate(
    artifact_dir: &str,
    weights_path: &str,
    tokenizer_path: &str,
    device: Device,
    prompt: &str,
    max_new_tokens: usize,
    temperature: f32,
) {
    assert!(!prompt.is_empty(), "prompt should not be empty");
    assert!(temperature.is_finite() && temperature > 0.0);
    let config = TrainingConfig::load(format!("{artifact_dir}/config.json"))
        .expect("training config should exist");
    let tokenizer = Gpt2Tokenizer::from_file(tokenizer_path);
    let mut tokens = tokenizer.encode(prompt);
    assert!(!tokens.is_empty(), "prompt should produce at least one token");

    let model = prepare_model(&config.model, &config.qlora, weights_path, &device);
    let adapter = ModuleRecord::load(format!("{artifact_dir}/adapter.bpk"))
        .expect("trained LoRA adapter should exist")
        .allow_partial(true);
    let model = model.load_record(adapter).valid();
    let context_size = model.n_positions;
    let vocab_size = config.model.vocab_size;

    for _ in 0..max_new_tokens {
        let start = tokens.len().saturating_sub(context_size);
        let context = &tokens[start..];
        let seq_len = context.len();
        let input = Tensor::<1, Int>::from_ints(context, &device).reshape([1, seq_len]);
        let logits = model.forward(input);
        let next_logits = logits
            .slice([0..1, seq_len - 1..seq_len, 0..vocab_size])
            .reshape([vocab_size])
            .div_scalar(temperature);
        let probabilities = softmax(next_logits, 0)
            .into_data()
            .try_into_vec_as::<f32>()
            .expect("generation probabilities should be readable");
        tokens.push(sample(&probabilities) as i32);
    }

    println!("{}", tokenizer.decode(&tokens));
}

fn sample(probabilities: &[f32]) -> usize {
    let mut cumulative = 0.0;
    let threshold = rand::thread_rng().gen_range(0.0..1.0);
    for (index, probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if cumulative >= threshold {
            return index;
        }
    }
    probabilities.len() - 1
}
