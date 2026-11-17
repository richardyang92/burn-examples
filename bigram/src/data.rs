use std::{fs::File, io::Read};

use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::{Dataset, DatasetError},
    },
    tensor::{Device, Int, Tensor},
};
use derive_new::new;
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

use crate::tokenizer::{SimpleTokenizerConfig, Tokenizer};

#[derive(Debug, new, Clone)]
pub struct TinyShakespeareItem {
    context: Vec<i16>,
    target: Vec<i16>,
}

pub struct TinyShakespeareDataset {
    block_size: usize,
    content: Vec<i16>,
}

impl TinyShakespeareDataset {
    pub fn new(dataset: &str, vocab: &str, split: &str) -> Self {
        let simple_tokenizer = SimpleTokenizerConfig::new(
            String::from(dataset),
            String::from(vocab))
            .init().expect("tokenizer config file should exist!");
        let mut tinyshakespeare = File::open(dataset).unwrap();
        let mut tinyshakespeare_contents = String::new();
        tinyshakespeare.read_to_string(&mut tinyshakespeare_contents)
            .expect(format!("read contents from {} should success", dataset).as_str());

        let tinyshakespeare_slice = tinyshakespeare_contents.as_str();
        let tinyshakespeare_len = tinyshakespeare_slice.len();
        let split_idx = tinyshakespeare_len * 7 / 10;
        let tinyshakespeare_slice = if split.eq("train") {
            &tinyshakespeare_slice[0..split_idx]
        } else {
            &tinyshakespeare_slice[split_idx + 1..tinyshakespeare_len]
        };

        let content = simple_tokenizer.encode(tinyshakespeare_slice)
            .par_iter().map(|item| *item as i16).collect::<Vec<i16>>();

        Self { 
            block_size: 8,
            content
        }
    }
}

impl Dataset<TinyShakespeareItem> for TinyShakespeareDataset {
    fn get(&self, index: usize) -> Result<TinyShakespeareItem, DatasetError> {
        let context = self.content.as_slice()[index..index + self.block_size].to_vec();
        let target = self.content.as_slice()[index + 1..index + self.block_size + 1].to_vec();
        Ok(TinyShakespeareItem {
            context, target
        })
    }

    fn len(&self) -> usize {
        self.content.len() - self.block_size
    }
}

#[derive(new)]
pub struct BigramBatcher;

#[derive(Debug, Clone)]
pub struct BigramBatch {
    pub inputs: Tensor<2, Int>,
    pub targets: Tensor<2, Int>,
}

impl Batcher<TinyShakespeareItem, BigramBatch> for BigramBatcher {
    fn batch(&self, items: Vec<TinyShakespeareItem>, device: &Device) -> BigramBatch {
        let inputs = items.par_iter()
            .map(|item| &item.context)
            .map(|context| Tensor::<1, Int>::from_ints(context.as_slice(), device))
            .collect::<Vec<Tensor<1, Int>>>();
        let inputs = Tensor::stack(inputs, 0);

        let targets = items.par_iter()
            .map(|item| &item.target)
            .map(|target| Tensor::<1, Int>::from_ints(target.as_slice(), device))
            .collect::<Vec<Tensor<1, Int>>>();
        let targets = Tensor::stack(targets, 0);

        BigramBatch {
            inputs,
            targets,
        }
    }
}
