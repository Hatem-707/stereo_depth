use image::{ImageReader, RgbImage, Rgb};
use ort::{ep::CUDA, inputs, value::Tensor};
use rayon::prelude::*;

use crate::ffi::disparty_map;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[cxx::bridge]
mod ffi {
    unsafe extern "C++" {
        include!("stereo_depth/include/kernels.h");
        fn disparty_map(
            ft_left: &[f32],
            ft_right: &[f32],
            gray_left: &[u8],
            gray_right: &[u8],
            res: &mut [f32],
            img_dim:[u32; 2],
        );
    }
}

fn preprocess(img: &[u8]) -> Vec<f32> {
    let means: [f32; 3] =[123.675, 116.28, 103.53];
    let std: [f32; 3] =[58.395, 57.12, 57.375];

    let mut out = vec![0.0_f32; img.len()];

    let (r_slice, rest) = out.split_at_mut(img.len() / 3);
    let (g_slice, b_slice) = rest.split_at_mut(img.len() / 3);

    r_slice
        .par_iter_mut()
        .zip(g_slice.par_iter_mut().zip(b_slice.par_iter_mut()))
        .enumerate()
        .for_each(|(ind, (r, (g, b)))| {
            *r = (img[ind * 3] as f32 - means[0]) / std[0];
            *g = (img[ind * 3 + 1] as f32 - means[1]) / std[1];
            *b = (img[ind * 3 + 2] as f32 - means[2]) / std[2];
        });

    out
}

// Procedural Jet Colormap: Blue (far) -> Cyan -> Green -> Yellow -> Red (close)
fn depth_to_color(v: f32) -> Rgb<u8> {
    let r = (1.5 - (v * 4.0 - 3.0).abs()).clamp(0.0, 1.0);
    let g = (1.5 - (v * 4.0 - 2.0).abs()).clamp(0.0, 1.0);
    let b = (1.5 - (v * 4.0 - 1.0).abs()).clamp(0.0, 1.0);
    Rgb([(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8])
}

fn main() -> Result<()> {
    use ort::session::{Session, builder::GraphOptimizationLevel};

    let mut model = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(4)?
        .with_execution_providers([CUDA::default().build()])?
        .commit_from_file("dinov2_vits14_optimized.onnx")?;

    let left_image = ImageReader::open("left.png")?.decode()?;
    let right_image = ImageReader::open("right.png")?.decode()?;

    let w = left_image.width();
    let h = left_image.height();

    let mut normal = preprocess(left_image.as_rgb8().unwrap().iter().as_slice());
    normal.reserve(normal.len());
    normal.extend(preprocess(right_image.as_rgb8().unwrap().iter().as_slice()));

    let input_tensor = Tensor::from_array((
        [2usize, 3, h as usize, w as usize],
        normal,
    ))?;
    let output = model.run(inputs!["input" => input_tensor])?;
    let ft_map: (&ort::value::Shape, &[f32]) = output["feature_map"].try_extract_tensor()?;
    let data = ft_map.1.iter().copied().collect::<Vec<f32>>();

    let gray_left = left_image.to_luma8();
    let gray_right = right_image.to_luma8();

    let mut disparity_out = vec![0.0_f32; (w * h) as usize];

    println!("Starting Disparity Pipeline...");
    disparty_map(
        &data[0..data.len() / 2],
        &data[(data.len() / 2)..],
        &gray_left,
        &gray_right,
        &mut disparity_out,
        [w, h],
    );
    println!("Pipeline Complete. Saving Heatmap...");

    let mut min_val = f32::MAX;
    let mut max_val = f32::MIN;
    for &val in &disparity_out {
        if val < min_val { min_val = val; }
        if val > max_val { max_val = val; }
    }

    if max_val - min_val < 1e-6 {
        max_val = min_val + 1.0;
    }

    let mut img_buf = RgbImage::new(w, h);
    for (x, y, pixel) in img_buf.enumerate_pixels_mut() {
        let idx = (y * w + x) as usize;
        // Normalize between 0.0 and 1.0
        let norm = ((disparity_out[idx] - min_val) / (max_val - min_val)).clamp(0.0, 1.0);
        *pixel = depth_to_color(norm);
    }

    img_buf.save("disparity_heatmap.png")?;
    println!("Saved beautifully to disparity_heatmap.png!");

    Ok(())
}