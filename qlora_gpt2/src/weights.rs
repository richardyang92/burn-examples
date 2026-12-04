use burn::store::{ModuleSnapshot, SafetensorsStore};

use crate::model::Gpt2Model;

pub fn load_pretrained(model: &mut Gpt2Model, path: &str) {
    let mut store = SafetensorsStore::from_file(path)
        .with_regex(r"^(wte|wpe|h|ln_f)\.")
        .with_key_remapping(r"^transformer\.", "")
        .with_key_remapping(r"^(.*\.ln_[12]|ln_f)\.weight$", "$1.gamma")
        .with_key_remapping(r"^(.*\.ln_[12]|ln_f)\.bias$", "$1.beta");
    let result = model
        .load_from(&mut store)
        .expect("GPT-2 SafeTensors weights should load");
    assert!(
        result.missing.is_empty(),
        "missing GPT-2 tensors: {:?}",
        result.missing
    );
    assert!(
        result.unused.is_empty(),
        "unused GPT-2 tensors: {:?}",
        result.unused
    );
    assert!(
        result.errors.is_empty(),
        "GPT-2 tensor errors: {:?}",
        result.errors
    );
}
