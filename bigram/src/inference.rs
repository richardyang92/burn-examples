use burn::{config::Config, store::ModuleRecord, tensor::{activation::softmax, Device, Int, Tensor}};
use rand::Rng;

use crate::{tokenizer::{SimpleTokenizerConfig, Tokenizer}, training::TrainingConfig};

const TINY_SHAKESPEARE: &str = "bigram/data/tinyshakespeare.txt";
const TOKENIZER_VOCAB: &str = "bigram/data/tokenizer.txt";

pub fn generate(artifact_dir: &str, device: Device, input: &str, max_new_token: usize) {
    let config = TrainingConfig::load(format!("{artifact_dir}/config.json"))
    .expect("Config should exist for the model");
    let record = ModuleRecord::load(format!("{artifact_dir}/model.bpk"))
        .expect("Trained model should exist");

    let model = config.model.init_with(record, &device);
    let simple_tokenizer = SimpleTokenizerConfig::new(
        String::from(TINY_SHAKESPEARE),
        String::from(TOKENIZER_VOCAB))
        .init().expect("tokenizer config file should exist!");

    let encoded_str = simple_tokenizer.encode(input);
    let context = encoded_str.as_slice().into_iter().map(|item| *item as i16).collect::<Vec<i16>>();
    let mut input = Tensor::<1, Int>::from_ints(context.as_slice(), &device);

    for _ in 0..max_new_token {
        // println!("input: {:?}", input.to_data().value);
        let [input_dim] = input.dims();
        let logits = model.forward(input.clone().reshape([1, input_dim]));
        let [b, t, c] = logits.dims();
        let probs: Tensor<2> = softmax(logits.slice([0..b, t-1..t, 0..c]).squeeze_dim::<2>(1), 1);
        let prob_elems = probs.to_data().try_into_vec_as::<f32>()
            .expect("probabilities should be readable from the device");
        // println!("prob_elems: {:?}", prob_elems.len());
        let elem_next = sample_distribution(&prob_elems);
        // println!("elem_next={:?}", elem_next);
        let input_next = Tensor::<1, Int>::from_ints([elem_next as i32], &device);
        input = Tensor::cat(vec![input.clone(), input_next], 0);
    }

    let tokens = input.to_data().try_into_vec_as::<i32>()
        .expect("generated tokens should be readable from the device")
        .into_iter().map(|item| item as usize).collect::<Vec<usize>>();
    println!("{:?}", simple_tokenizer.decode(&tokens));
}

fn sample_distribution(distribution: &[f32]) -> usize {
    let mut cdf = Vec::with_capacity(distribution.len());  
    let mut sum = 0.0;
    for &prob in distribution.iter() {
        sum += prob;
        cdf.push(sum);
    }  
  
    // Normalize the CDF if necessary  
    let cdf_last = *cdf.last().unwrap();  
    if cdf_last != 1.0 {  
        for cdf_val in cdf.iter_mut() {  
            *cdf_val /= cdf_last;  
        }  
    }  
  
    let mut rng = rand::thread_rng();
    let random_value = rng.gen_range(0f32..1f32);
  
    // Step 4: Find the index in the CDF  
    cdf.iter().position(|&x| x >= random_value).unwrap_or_else(|| cdf.len() - 1)
}
