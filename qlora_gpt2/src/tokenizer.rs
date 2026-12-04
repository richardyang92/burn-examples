use tokenizers::Tokenizer;

pub struct Gpt2Tokenizer {
    inner: Tokenizer,
}

impl Gpt2Tokenizer {
    pub fn from_file(path: &str) -> Self {
        let inner = Tokenizer::from_file(path)
            .unwrap_or_else(|error| panic!("failed to load GPT-2 tokenizer {path}: {error}"));
        Self { inner }
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        self.inner
            .encode(text, true)
            .expect("GPT-2 tokenizer should encode input")
            .get_ids()
            .iter()
            .map(|id| i32::try_from(*id).expect("GPT-2 token id should fit in i32"))
            .collect()
    }

    pub fn decode(&self, tokens: &[i32]) -> String {
        let tokens = tokens
            .iter()
            .map(|id| u32::try_from(*id).expect("token id should be non-negative"))
            .collect::<Vec<_>>();
        self.inner
            .decode(&tokens, true)
            .expect("GPT-2 tokenizer should decode tokens")
    }
}
