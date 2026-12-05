use burn::store::{ModuleSnapshot, SafetensorsStore};

use crate::model::Gpt2Model;

pub fn load_pretrained(model: &mut Gpt2Model, path: &str) {
    let mut store = SafetensorsStore::from_file(path)
        .with_regex(
            r"^((wte|wpe|ln_f)\.|h\.[0-9]+\.(ln_[12]|attn\.c_(attn|proj)|mlp\.c_(fc|proj))\.)",
        )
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
    let expected_unused = (0..model.n_layer)
        .map(|layer| format!("h.{layer}.attn.bias"))
        .collect::<Vec<_>>();
    let unexpected_unused = result
        .unused
        .iter()
        .filter(|path| !expected_unused.contains(*path))
        .collect::<Vec<_>>();
    assert!(
        unexpected_unused.is_empty(),
        "unexpected unused GPT-2 tensors: {unexpected_unused:?}"
    );
    assert!(
        result.errors.is_empty(),
        "GPT-2 tensor errors: {:?}",
        result.errors
    );
}
