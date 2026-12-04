use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::{Dataset, DatasetError},
    },
    tensor::{Device, Int, Tensor},
};

#[derive(Debug, Clone)]
pub struct Gpt2Item {
    inputs: Vec<i32>,
    targets: Vec<i32>,
}

pub struct Gpt2Dataset {
    tokens: Vec<i32>,
    block_size: usize,
}

impl Gpt2Dataset {
    pub fn new(tokens: Vec<i32>, block_size: usize, train: bool) -> Self {
        assert!(block_size > 0);
        let split = tokens.len() * 9 / 10;
        let tokens = if train {
            tokens[..split].to_vec()
        } else {
            tokens[split..].to_vec()
        };
        assert!(
            tokens.len() > block_size,
            "dataset split needs at least {} tokens, got {}",
            block_size + 1,
            tokens.len()
        );
        Self { tokens, block_size }
    }
}

impl Dataset<Gpt2Item> for Gpt2Dataset {
    fn get(&self, index: usize) -> Result<Gpt2Item, DatasetError> {
        let start = index * self.block_size;
        let end = start + self.block_size;
        Ok(Gpt2Item {
            inputs: self.tokens[start..end].to_vec(),
            targets: self.tokens[start + 1..=end].to_vec(),
        })
    }

    fn len(&self) -> usize {
        (self.tokens.len() - 1) / self.block_size
    }
}

#[derive(Clone, Default)]
pub struct Gpt2Batcher;

#[derive(Debug, Clone)]
pub struct Gpt2Batch {
    pub inputs: Tensor<2, Int>,
    pub targets: Tensor<2, Int>,
}

impl Batcher<Gpt2Item, Gpt2Batch> for Gpt2Batcher {
    fn batch(&self, items: Vec<Gpt2Item>, device: &Device) -> Gpt2Batch {
        let inputs = items
            .iter()
            .map(|item| Tensor::<1, Int>::from_ints(item.inputs.as_slice(), device))
            .collect::<Vec<_>>();
        let targets = items
            .iter()
            .map(|item| Tensor::<1, Int>::from_ints(item.targets.as_slice(), device))
            .collect::<Vec<_>>();
        Gpt2Batch {
            inputs: Tensor::stack(inputs, 0),
            targets: Tensor::stack(targets, 0),
        }
    }
}
