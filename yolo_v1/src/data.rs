use std::{fs::{read_dir, File}, io::BufReader, path::Path, vec};


use burn::{data::{dataloader::batcher::Batcher, dataset::{Dataset, DatasetError}}, tensor::{Device, Tensor, TensorData}};
use derive_new::new;
use image::{imageops::FilterType::Nearest, io::Reader as ImageReader, GenericImageView};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use xml::{common::Position, reader::XmlEvent, ParserConfig};


const WIDTH: usize = 448;
const HEIGHT: usize = 448;
const SEGMENT: usize = 7;

pub const OBJ_CLASSES: [&str; 20] = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
];

#[derive(Debug)]
pub struct VocObjBox {
    box_class: String,
    xmin: usize,
    ymin: usize,
    xmax: usize,
    ymax: usize,
}

impl VocObjBox {
    pub fn new() -> Self {
        Self {
            box_class: String::new(),
            xmin: 0,
            ymin: 0,
            xmax: 0,
            ymax: 0,
        }
    }

    fn get_label_class_idx(&self) -> (usize, bool) {
        let mut class_idx = 0;
        let mut has_obj = false;

        for obj_class in OBJ_CLASSES {
            if self.box_class.as_str().eq(obj_class) {
                has_obj = true;
                break;
            }
            class_idx += 1;
        }
        (class_idx, has_obj)
    }
}

#[derive(Debug)]
pub struct VocLabel {
    width: usize,
    height: usize,
    obj_boxes: Vec<VocObjBox>,
}

impl VocLabel {
    pub fn new(label_path: &Path) -> Self {
        let file = File::open(label_path).unwrap();
        let mut reader = ParserConfig::default()
            .ignore_root_level_whitespace(false)
            .create_reader(BufReader::new(file));

        let mut width = 0;
        let mut height = 0;
        let mut obj_boxes = Vec::<VocObjBox>::new();

        let mut element_name = String::new();

        let mut begin_resolve = false;

        loop {
            match reader.next() {
                Ok(e) => {
                    // print!("{}\t", reader.position());
    
                    match e {
                        XmlEvent::StartDocument { .. } => {
                            // println!("StartDocument({version}, {encoding})");
                        },
                        XmlEvent::EndDocument => {
                            // println!("EndDocument");
                            break;
                        }
                        XmlEvent::StartElement { name, .. } => {
                            // println!("StartElement({name})");
                            let cur_element_name = name.local_name;
                            if !element_name.eq(&cur_element_name) {
                                element_name = cur_element_name;
                            }
                            if element_name.as_str().eq("object") {
                                obj_boxes.push(VocObjBox::new());
                                begin_resolve = true;
                            }
                        }
                        XmlEvent::EndElement { .. } => {
                            // println!("EndElement({name})");
                            if element_name.as_str().eq("object") {
                                begin_resolve = false;
                            }
                            element_name = String::new();
                        },
                        XmlEvent::Characters(data) => {
                            // println!(r#"Characters("{}")"#, data.escape_debug());
                            let element_name_str = element_name.as_str();
                            if element_name_str.eq("name") && !begin_resolve {
                                continue;
                            }
                            if element_name_str.eq("width") {
                                width = data.parse().unwrap_or(0);
                            } else if element_name_str.eq("height") {
                                height = data.parse().unwrap_or(0);
                            } else if element_name_str.eq("name") {
                                if let Some(obj_box) = obj_boxes.last_mut() {
                                    obj_box.box_class = data;
                                }
                            } else if element_name_str.eq("xmin") {
                                if let Some(obj_box) = obj_boxes.last_mut() {
                                    obj_box.xmin = data.parse().unwrap_or(0);
                                }
                            } else if element_name_str.eq("ymin") {
                                if let Some(obj_box) = obj_boxes.last_mut() {
                                    obj_box.ymin = data.parse().unwrap_or(0);
                                }
                            } else if element_name_str.eq("xmax") {
                                if let Some(obj_box) = obj_boxes.last_mut() {
                                    obj_box.xmax = data.parse().unwrap_or(0);
                                }
                            } else if element_name_str.eq("ymax") {
                                if let Some(obj_box) = obj_boxes.last_mut() {
                                    obj_box.ymax = data.parse().unwrap_or(0);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Err(e) => {
                    eprintln!("Error at {}: {e}", reader.position());
                    break;
                },
            }
        }
        // println!("obj_boxes: {:?}", obj_boxes);

        if width != WIDTH || height != HEIGHT {
            let (ratio_x, ratio_y) = (WIDTH as f32 / width as f32, HEIGHT as f32 / height as f32);
            for obj_box in &mut obj_boxes {
                obj_box.xmin = (obj_box.xmin as f32 * ratio_x) as usize;
                obj_box.ymin = (obj_box.ymin as f32 * ratio_y) as usize;
                obj_box.xmax = (obj_box.xmax as f32 * ratio_x) as usize;
                obj_box.ymax = (obj_box.ymax as f32 * ratio_y) as usize;
            }
        }
        Self {
            width: WIDTH,
            height: HEIGHT,
            obj_boxes,
        }
    }
}

pub trait ItemLoader {
    fn load_image(&self) -> Option<Vec<u8>>;
    fn load_lable(&self) -> Option<Vec<f32>>;
}

#[derive(Debug, Clone)]
pub struct VocItem {
    pub image: Vec<u8>,
    pub label: Vec<f32>,
}

#[derive(Debug, Clone, new)]
pub struct VocItemLoader {
    pub image_path: String,
    pub label_path: String,
}

impl ItemLoader for VocItemLoader {
    fn load_image(&self) -> Option<Vec<u8>> {
        let image_path = &self.image_path;
        // println!("load image: {}", image_path);
        let mut jpg = ImageReader::open(image_path)
            .expect(format!("load image {} failed", image_path).as_str())
            .decode().expect(format!("decode image {} failed", image_path).as_str());
        // resize image to 448x448
        if jpg.width() != WIDTH as u32 || jpg.height() != HEIGHT as u32 {
            jpg = jpg.resize_exact(WIDTH as u32, HEIGHT as u32, Nearest);
        }
        let image_buffer = match jpg {
            image::DynamicImage::ImageRgb8(rgb) => rgb,
            _ => jpg.to_rgb8(),
        };
        let mut rgb = vec![0u8; WIDTH * HEIGHT * 3];
        for (x, y, pixel) in image_buffer.enumerate_pixels() {
            // println!("(i,j)=({}, {})", x, y);
            let index = y as usize * WIDTH + x as usize;
            rgb[index] = pixel.0[0];
            rgb[WIDTH * HEIGHT + index] = pixel.0[1];
            rgb[WIDTH * HEIGHT * 2 + index] = pixel.0[2];
        }
        Some(rgb)
    }

    fn load_lable(&self) -> Option<Vec<f32>> {
        let label_path = &self.label_path;
        let voc_label = VocLabel::new(Path::new(label_path));
        // println!("origin label: {:?}", label_path);

        if voc_label.width != WIDTH || voc_label.height != HEIGHT {
            return None;
        }

        let mut label = vec![0f32; 30 * SEGMENT * SEGMENT];

        let cell_size_x = (WIDTH / SEGMENT) as f32;
        let cell_size_y = (HEIGHT / SEGMENT) as f32;
        
        for obj_box in voc_label.obj_boxes {
            let (class_idx, has_obj) = obj_box.get_label_class_idx();

            if !has_obj {
                continue;
            }

            let (box_w, box_h) = (obj_box.xmax.abs_diff(obj_box.xmin), obj_box.ymax.abs_diff(obj_box.ymin));
            let (cx, cy) = ((obj_box.xmin + obj_box.xmax) as f32 / 2f32, (obj_box.ymin + obj_box.ymax) as f32 / 2f32);
            let (i, j) = (libm::floor((cx / cell_size_x) as f64) as usize, libm::floor((cy / cell_size_y) as f64) as usize);
            let (delta_x, delta_y) = ((cx - cell_size_x * i as f32) / cell_size_x as f32,
                (cy - cell_size_y * j as f32) / cell_size_y as f32);
            label[i * SEGMENT + j] = delta_x;
            label[1 * SEGMENT * SEGMENT + i * SEGMENT + j] = delta_y;
            label[2 * SEGMENT * SEGMENT + i * SEGMENT + j] = box_w as f32/ WIDTH as f32;
            label[3 * SEGMENT * SEGMENT + i * SEGMENT + j] = box_h as f32 / HEIGHT as f32;
            label[4 * SEGMENT * SEGMENT + i * SEGMENT + j] = 1f32;
            label[5 * SEGMENT * SEGMENT + i * SEGMENT + j] = delta_x;
            label[6 * SEGMENT * SEGMENT + i * SEGMENT + j] = delta_y;
            label[7 * SEGMENT * SEGMENT + i * SEGMENT + j] = box_w as f32/ WIDTH as f32;
            label[8 * SEGMENT * SEGMENT + i * SEGMENT + j] = box_h as f32 / HEIGHT as f32;
            label[9 * SEGMENT * SEGMENT + i * SEGMENT + j] = 1f32;
            label[(class_idx + 10) * SEGMENT * SEGMENT + i * SEGMENT + j] = 1f32;
        }
        Some(label)
    }
}

#[derive(Debug, Clone, Default)]
pub struct YoloV1Batcher;

impl YoloV1Batcher {
    pub fn new() -> Self {
        Self
    }
}

#[derive(Debug, Clone)]
pub struct YoloV1Batch {
    pub images: Tensor<4>,
    pub targets: Tensor<4>,
}

impl Batcher<VocItem, YoloV1Batch> for YoloV1Batcher {
    fn batch(&self, items: Vec<VocItem>, device: &Device) -> YoloV1Batch {
        let images = items
            .iter()
            .map(|item| item.image.as_slice())
            .map(|image| TensorData::from(image))
            .map(|data| data.convert::<f32>())
            .map(|data| Tensor::<1>::from_data(data, device))
            .map(|tensor| tensor.reshape([1, 3, HEIGHT, WIDTH]))
            .collect();

        let targets = items
            .iter()
            .map(|item| item.label.as_slice())
            .map(|label| TensorData::from(label))
            .map(|data| data.convert::<f32>())
            .map(|data| Tensor::<1>::from_data(data, device))
            .map(|tensor| tensor.reshape([1, 30, SEGMENT, SEGMENT]))
            .collect();

        let images = Tensor::cat(images, 0) / 255.0;
        let targets = Tensor::cat(targets, 0);

        YoloV1Batch { images, targets }
    }
}

#[derive(Debug)]
pub struct VocDataset {
    voc_items: Vec<VocItemLoader>
}

impl Dataset<VocItem> for VocDataset {
    fn get(&self, index: usize) -> Result<VocItem, DatasetError> {
        // println!("index={}", index);
        let item_path = &self.voc_items[index];
        // println!("item_path={:?}", item_path);
        let label = item_path.load_lable();
        // println!("label={:?}", label);
        let image = item_path.load_image();
        // println!("image={:?}", image);

        if let Some(image) = image {
            if let Some(label) = label {
                return Ok(VocItem { image, label });
            }
        }

        Err(DatasetError::new(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("VOC item {index} could not be loaded"),
        )))
    }

    fn len(&self) -> usize {
        self.voc_items.len()
    }
}

impl VocDataset {
    pub fn new(voc_path: &str) -> Self {
        let voc_dir = Path::new(voc_path);
        let image_dir = voc_dir.join("JPEGImages");
        let label_dir = voc_dir.join("Annotations");

        let mut image_paths = Self::load_file_names(&image_dir, "jpg");
        let mut label_paths = Self::load_file_names(&label_dir, "xml");

        image_paths.sort();
        label_paths.sort();

        let voc_items = image_paths.into_iter()
            .zip(label_paths)
            .map(|(image_path, label_path)|
                VocItemLoader {
                    image_path,
                    label_path
                })
            .collect();

        Self {
            voc_items
        }
    }

    pub fn shuffle_with_seed(&mut self, seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        self.voc_items.shuffle(&mut rng);
    }

    pub fn split_by_ratio(&self, ratio: usize) -> (Self, Self) {
        assert!(ratio <= 10);
        let total_len = self.voc_items.len();
        let split_index = ratio * total_len / 10;
        let (train_slice, valid_slice) = self.voc_items.split_at(split_index);

        (Self { voc_items: train_slice.to_vec() }, Self { voc_items: valid_slice.to_vec() })
    }

    fn load_file_names(image_dir: &Path, suffix: &str) -> Vec<String> {
        read_dir(image_dir)
        .expect(format!("open {:?} failed", image_dir).as_str())
        .map(|entry| entry.unwrap().path())
        .filter_map(|path|
            match path.extension().and_then(|ext| ext.to_str()) {
                Some(extension) if extension.eq_ignore_ascii_case(suffix) => {
                    Some(String::from(path.to_str().unwrap()))
                },
                _ => None,
            })
        .collect()
    }
}