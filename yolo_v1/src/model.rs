use std::fmt::Display;

use burn::{
    config::Config,
    module::Module,
    nn::{
        conv::{Conv2d, Conv2dConfig},
        pool::{MaxPool2d, MaxPool2dConfig},
        BatchNorm, BatchNormConfig, Dropout, DropoutConfig, Linear, LinearConfig, PaddingConfig2d,
    },
    tensor::{activation::leaky_relu, Device, ExecutionError, Tensor},
    train::{
        metric::{Adaptor, LossInput},
        InferenceStep, ItemLazy, TrainOutput, TrainStep,
    },
};

use crate::data::YoloV1Batch;

use derive_new::new;

const SEGMENT: usize = 7;

#[derive(Module, Debug, new)]
pub struct YoloV1Loss {
    l_coord: f32,
    l_noobj: f32,
}

impl YoloV1Loss {
    fn compute_iou(predict: Tensor<4>, target: Tensor<4>) -> Tensor<4> {
        let predict_xy = predict.clone().slice_dim(1, 0..2) / SEGMENT as f32;
        let predict_wh = predict.slice_dim(1, 2..4).clamp_min(0);
        let target_xy = target.clone().slice_dim(1, 0..2) / SEGMENT as f32;
        let target_wh = target.slice_dim(1, 2..4).clamp_min(0);

        let predict_min = predict_xy.clone() - predict_wh.clone() / 2;
        let predict_max = predict_xy + predict_wh.clone() / 2;
        let target_min = target_xy.clone() - target_wh.clone() / 2;
        let target_max = target_xy + target_wh.clone() / 2;

        let intersection_wh = (predict_max.min_pair(target_max)
            - predict_min.max_pair(target_min))
            .clamp_min(0);
        let intersection = intersection_wh.clone().slice_dim(1, 0..1)
            * intersection_wh.slice_dim(1, 1..2);
        let predict_area = predict_wh.clone().slice_dim(1, 0..1)
            * predict_wh.slice_dim(1, 1..2);
        let target_area = target_wh.clone().slice_dim(1, 0..1)
            * target_wh.slice_dim(1, 1..2);
        let union = predict_area + target_area - intersection.clone();

        intersection / union.clamp_min(1e-6)
    }

    pub fn forward(&self, predicts: Tensor<4>, targets: Tensor<4>) -> Tensor<1> {
        let [batch_size, channels, segment_h, segment_w] = predicts.dims();
        assert_eq!(channels, 30);
        assert_eq!(segment_h, SEGMENT);
        assert_eq!(segment_w, SEGMENT);
        assert_eq!(targets.dims(), predicts.dims());

        let predict_box_1 = predicts.clone().slice_dim(1, 0..5);
        let predict_box_2 = predicts.clone().slice_dim(1, 5..10);
        let predict_probs = predicts.slice_dim(1, 10..30);
        let target_box = targets.clone().slice_dim(1, 0..5);
        let target_probs = targets.slice_dim(1, 10..30);

        let detached_predicts = predict_box_1.clone().detach();
        let iou_1 = Self::compute_iou(detached_predicts, target_box.clone());
        let detached_predicts = predict_box_2.clone().detach();
        let iou_2 = Self::compute_iou(detached_predicts, target_box.clone());
        let responsible_mask = iou_1.greater(iou_2).float();
        let no_responsible_mask = responsible_mask.clone().equal_elem(0).float();

        let responsible_box = predict_box_1.clone() * responsible_mask.clone()
            + predict_box_2.clone() * no_responsible_mask.clone();
        let no_responsible_box = predict_box_1 * no_responsible_mask
            + predict_box_2 * responsible_mask;

        let object_mask = target_box.clone().slice_dim(1, 4..5);
        let no_object_mask = object_mask.clone().equal_elem(0).float();

        let responsible_xy = responsible_box.clone().slice_dim(1, 0..2);
        let target_xy = target_box.clone().slice_dim(1, 0..2);
        let responsible_wh = responsible_box.clone().slice_dim(1, 2..4).clamp_min(1e-6);
        let target_wh = target_box.slice_dim(1, 2..4).clamp_min(1e-6);
        let coordinate_loss = ((responsible_xy - target_xy).square().sum_dim(1)
            + (responsible_wh.sqrt() - target_wh.sqrt()).square().sum_dim(1))
            * object_mask.clone()
            * self.l_coord;

        let responsible_confidence = responsible_box.slice_dim(1, 4..5);
        let no_responsible_confidence = no_responsible_box.slice_dim(1, 4..5);
        let confidence_loss = (responsible_confidence.clone() - object_mask.clone())
            .square()
            * object_mask.clone()
            + self.l_noobj
                * (no_responsible_confidence.square()
                    + responsible_confidence.square() * no_object_mask);

        let class_loss = (predict_probs - target_probs).square().sum_dim(1) * object_mask;

        (coordinate_loss + confidence_loss + class_loss).sum() / batch_size as f32
    }
}

#[derive(Config, Debug)]
pub struct YoloV1LossConfig {
    #[config(default = 5.0)]
    l_coord: f32,
    #[config(default = 0.5)]
    l_noobj: f32,
}

impl YoloV1LossConfig {
    pub fn init(&self) -> YoloV1Loss {
        YoloV1Loss {
            l_coord: self.l_coord,
            l_noobj: self.l_noobj,
        }
    }
}

#[derive(Debug)]
pub struct YoloV1RegressionOutput {
    /// The loss.
    pub loss: Tensor<1>,
    /// The output.
    pub output: Tensor<4>,
}

impl Display for YoloV1RegressionOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let loss_val = self.loss.to_data().try_to_vec::<f32>()
            .expect("loss should be convertible to f32");
        write!(f, "{}", loss_val[0])
    }
}

impl Adaptor<LossInput> for YoloV1RegressionOutput {
    fn adapt(&self) -> LossInput {
        LossInput::new(self.loss.clone())
    }
}

impl ItemLazy for YoloV1RegressionOutput {
    fn sync(self) -> Result<Self, ExecutionError> {
        self.loss.device().flush()?;

        Ok(self)
    }
}

#[derive(Module, Debug, Default, new)]
pub struct LeakyReLU { }

impl LeakyReLU {
    pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        leaky_relu(input, 0.01)
    }
}

#[derive(Config, Debug)]
pub struct ConvBlock2dConfig {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    #[config(default = 1)]
    stride: usize,
    #[config(default = 0)]
    padding: usize,
}

impl ConvBlock2dConfig {
    pub fn init(&self, device: &Device) -> ConvBlock2d {
        let conv2d = Conv2dConfig::new([self.in_channels, self.out_channels], [self.kernel_size, self.kernel_size])
                .with_padding(PaddingConfig2d::Explicit(self.padding, self.padding, self.padding, self.padding))
                .with_stride([self.stride, self.stride]).init(device);
        let batch_norm = BatchNormConfig::new(self.out_channels).init(device);
        let leaky_relu = LeakyReLU::new();
        ConvBlock2d {
            conv2d, batch_norm, leaky_relu,
        }
    }
}

#[derive(Module, Debug)]
pub struct ConvBlock2d {
    conv2d: Conv2d,
    batch_norm: BatchNorm,
    leaky_relu: LeakyReLU,
}

impl ConvBlock2d {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = self.conv2d.forward(input);
        let x = self.batch_norm.forward(x);
        self.leaky_relu.forward(x)
    }
}

#[derive(Module, Debug)]
pub struct YoloV1 {
    conv1: ConvBlock2d,
    pool1: MaxPool2d,
    conv2: ConvBlock2d,
    pool2: MaxPool2d,
    conv3_1: ConvBlock2d,
    conv3_2: ConvBlock2d,
    conv3_3: ConvBlock2d,
    conv3_4: ConvBlock2d,
    pool3: MaxPool2d,
    conv4_1: ConvBlock2d,
    conv4_2: ConvBlock2d,
    conv4_3: ConvBlock2d,
    conv4_4: ConvBlock2d,
    conv4_5: ConvBlock2d,
    conv4_6: ConvBlock2d,
    conv4_7: ConvBlock2d,
    conv4_8: ConvBlock2d,
    conv4_9: ConvBlock2d,
    conv4_10: ConvBlock2d,
    pool4: MaxPool2d,
    conv5_1: ConvBlock2d,
    conv5_2: ConvBlock2d,
    conv5_3: ConvBlock2d,
    conv5_4: ConvBlock2d,
    conv5_5: ConvBlock2d,
    pool5: MaxPool2d,
    conv6_1: ConvBlock2d,
    conv6_2: ConvBlock2d,
    fc1: Linear,
    fc2: Linear,
    dropout: Dropout,
}

impl YoloV1 {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = self.conv1.forward(input);
        let x = self.pool1.forward(x);
        let x = self.conv2.forward(x);
        let x = self.pool2.forward(x);
        let x = self.conv3_1.forward(x);
        let x = self.conv3_2.forward(x);
        let x = self.conv3_3.forward(x);
        let x = self.conv3_4.forward(x);
        let x= self.pool3.forward(x);
        let x = self.conv4_1.forward(x);
        let x = self.conv4_2.forward(x);
        let x = self.conv4_3.forward(x);
        let x = self.conv4_4.forward(x);
        let x = self.conv4_5.forward(x);
        let x = self.conv4_6.forward(x);
        let x = self.conv4_7.forward(x);
        let x = self.conv4_8.forward(x);
        let x = self.conv4_9.forward(x);
        let x = self.conv4_10.forward(x);
        let x = self.pool4.forward(x);
        let x = self.conv5_1.forward(x);
        let x = self.conv5_2.forward(x);
        let x = self.conv5_3.forward(x);
        let x = self.conv5_4.forward(x);
        let x = self.pool5.forward(x);
        let x = self.conv6_1.forward(x);
        let x = self.conv6_2.forward(x);

        let [batch_size, channels, height, width] = x.dims();
        let x = x.reshape([batch_size, channels * height * width]);

        let x = self.fc1.forward(x);
        let x = leaky_relu(x, 0.01);
        let x = self.dropout.forward(x);
        let x = self.fc2.forward(x);
        burn::tensor::activation::sigmoid(x.reshape([batch_size, 30, SEGMENT, SEGMENT]))
    }

    pub fn forward_regression(&self, images: Tensor<4>, targets: Tensor<4>) -> YoloV1RegressionOutput {
        let output = self.forward(images);
        let loss = YoloV1LossConfig::new().init().forward(output.clone(), targets);
        YoloV1RegressionOutput { loss, output }
    }
}

#[derive(Config, Debug)]
pub struct YoloV1Config {
    segments_number: usize,
    boxes_number: usize,
    #[config(default = 0.3)]
    dropout_prob: f64,
}

impl YoloV1Config {
    pub fn init(&self, device: &Device) -> YoloV1 {
        let conv1 = ConvBlock2dConfig::new(3, 64, self.segments_number)
            .with_padding(1).with_stride(2).init(device);
        let pool1 = MaxPool2dConfig::new([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)).with_strides([2, 2]).init();
        let conv2 = ConvBlock2dConfig::new(64, 192, 3).init(device);
        let pool2 = MaxPool2dConfig::new([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)).with_strides([2, 2]).init();
        let conv3_1 = ConvBlock2dConfig::new(192, 128, 1).init(device);
        let conv3_2 = ConvBlock2dConfig::new(128, 256, 3).init(device);
        let conv3_3 = ConvBlock2dConfig::new(256, 256, 1).with_padding(1).init(device);
        let conv3_4 = ConvBlock2dConfig::new(256, 512, 3).init(device);
        let pool3 = MaxPool2dConfig::new([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)).with_strides([2, 2]).init();
        let conv4_1 = ConvBlock2dConfig::new(512, 256, 1).init(device);
        let conv4_2 = ConvBlock2dConfig::new(256, 512, 3).init(device);
        let conv4_3 = ConvBlock2dConfig::new(512, 256, 1).with_padding(1).init(device);
        let conv4_4 = ConvBlock2dConfig::new(256, 512, 3).init(device);
        let conv4_5 = ConvBlock2dConfig::new(512, 256, 1).with_padding(1).init(device);
        let conv4_6 = ConvBlock2dConfig::new(256, 512, 3).init(device);
        let conv4_7 = ConvBlock2dConfig::new(512, 256, 1).with_padding(1).init(device);
        let conv4_8 = ConvBlock2dConfig::new(256, 512, 3).init(device);
        let conv4_9 = ConvBlock2dConfig::new(512, 512, 1).with_padding(1).init(device);
        let conv4_10 = ConvBlock2dConfig::new(512, 1024, 3).init(device);
        let pool4 = MaxPool2dConfig::new([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)).with_strides([2, 2]).init();
        
        let conv5_1 = ConvBlock2dConfig::new(1024, 512, 1).init(device);
        let conv5_2 = ConvBlock2dConfig::new(512, 1024, 3).init(device);
        let conv5_3 = ConvBlock2dConfig::new(1024, 512, 1).with_padding(1).init(device);
        let conv5_4 = ConvBlock2dConfig::new(512, 1024, 3).init(device);
        let conv5_5 = ConvBlock2dConfig::new(1024, 1024, 3).init(device);
        let pool5 = MaxPool2dConfig::new([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)).with_strides([2, 2]).init();
        let conv6_1 = ConvBlock2dConfig::new(1024, 1024, 3).with_padding(1).init(device);
        let conv6_2 = ConvBlock2dConfig::new(1024, 1024, 3).with_padding(1).init(device);
        let fc1 = LinearConfig::new(1024 * self.segments_number * self.segments_number, 4096).init(device);
        let fc2 = LinearConfig::new(4096, 30 * self.segments_number * self.segments_number).init(device);
        let dropout = DropoutConfig::new(self.dropout_prob).init();

        YoloV1 {
            conv1,
            pool1,
            conv2,
            pool2,
            conv3_1,
            conv3_2,
            conv3_3,
            conv3_4,
            pool3,
            conv4_1,
            conv4_2,
            conv4_3,
            conv4_4,
            conv4_5,
            conv4_6,
            conv4_7,
            conv4_8,
            conv4_9,
            conv4_10,
            pool4,
            conv5_1,
            conv5_2,
            conv5_3,
            conv5_4,
            conv5_5,
            pool5,
            conv6_1,
            conv6_2,
            fc1,
            fc2,
            dropout,
        }
    }
}

impl TrainStep for YoloV1 {
    type Input = YoloV1Batch;
    type Output = YoloV1RegressionOutput;

    fn step(&self, batch: YoloV1Batch) -> TrainOutput<YoloV1RegressionOutput> {
        let item = self.forward_regression(batch.images, batch.targets);
        let grads = item.loss.backward();
        TrainOutput::new(self, grads, item)
    }
}

impl InferenceStep for YoloV1 {
    type Input = YoloV1Batch;
    type Output = YoloV1RegressionOutput;

    fn step(&self, batch: YoloV1Batch) -> YoloV1RegressionOutput {
        self.forward_regression(batch.images, batch.targets)
    }
}
