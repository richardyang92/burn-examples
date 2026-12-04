use burn::{
    config::Config,
    module::{Lora, Module, ParamGroup, QLora, Quantizer},
    tensor::{
        FloatDType,
        quantization::{Calibration, QuantScheme, QuantValue, ScaleDtype},
    },
};

use crate::model::{Gpt2Config, Gpt2Model};

#[derive(Config, Debug)]
pub struct QloraConfig {
    #[config(default = 8)]
    pub rank: usize,
    #[config(default = 16.0)]
    pub alpha: f64,
    #[config(default = 64)]
    pub block_size: usize,
}

pub fn target_group() -> ParamGroup {
    ParamGroup::from_regex(
        r"^h\.[0-9]+\.(attn\.c_attn|attn\.c_proj|mlp\.c_fc|mlp\.c_proj)\.weight$",
    )
    .expect("QLoRA target regex should be valid")
}

pub fn adapter_group() -> ParamGroup {
    ParamGroup::from_regex(r"\.lora\.(a|b)$").expect("LoRA adapter regex should be valid")
}

pub fn apply(model: Gpt2Model, config: &QloraConfig) -> Gpt2Model {
    assert!(config.block_size > 0);
    let group = target_group();
    let scheme = QuantScheme::default()
        .with_value(QuantValue::Q4S)
        .per_block([config.block_size as u8], ScaleDtype::F16);
    let mut quantizer = Quantizer::new(Calibration::MinMax, scheme);
    quantizer.set_param_group(group.clone());
    let lora = Lora::new(config.rank, config.alpha)
        .set_param_group(group)
        .set_dtype(FloatDType::F32);
    model.apply_qlora(QLora::new(lora, quantizer))
}

pub fn print_summary(model: &Gpt2Config, config: &QloraConfig) {
    let projections = [
        (model.n_embd, 3 * model.n_embd),
        (model.n_embd, model.n_embd),
        (model.n_embd, model.d_ff),
        (model.d_ff, model.n_embd),
    ];
    let parameters_per_layer: usize = projections
        .iter()
        .map(|(input, output)| config.rank * (input + output))
        .sum();
    println!(
        "QLoRA: {} layers, {} target matrices, {} trainable parameters, rank={}, alpha={}, Q4S block={}",
        model.n_layer,
        model.n_layer * 4,
        model.n_layer * parameters_per_layer,
        config.rank,
        config.alpha,
        config.block_size
    );
}
