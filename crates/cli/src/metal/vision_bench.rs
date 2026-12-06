//! `slipstone vision --mmproj <gguf> [--image <png|jpg>]...
//! [--sizes 640x640,...] [--repeat 3] [--cpu] [--out <json>]`: the Metal
//! `inkling2v` tower on each image (given files, and drawn pictures of
//! each size): the warm encode's GPU and wall milliseconds (the best of
//! `--repeat`, after one cold run), and with `--cpu` the host reference's
//! (`vision::encode_cpu`) time and the two embeddings' cosine and largest
//! difference. Exit 1 when a cosine falls below 0.9999.
#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use slipstone_engine::Refusal;
use slipstone_engine::ffi::metal::Device;
use slipstone_engine::inkling2::jpeg::decode_jpeg;
use slipstone_engine::inkling2::metal::vision::MetalVision;
use slipstone_engine::inkling2::vision::{
    MmprojWeights, RgbImage, decode_png, encode_cpu, preprocess_image,
};

use super::{bad, num, obj, report, text};

/// The cosine the tower must reach against the host reference.
const COSINE_MIN: f64 = 0.9999;

/// A drawn picture: smooth gradients, a disc, a little texture.
fn picture(w: u32, h: u32) -> Result<RgbImage, Refusal> {
    let mut px = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let disc = ((fx - 0.6).powi(2) + (fy - 0.4).powi(2)).sqrt() < 0.2;
            for c in 0..3_u32 {
                let base = match c {
                    0 => 255.0 * fx,
                    1 => 255.0 * fy,
                    _ => 128.0 + 100.0 * (fx * 9.0).sin(),
                };
                let tex = ((x * 7 + y * 13 + c * 5) % 17) as f32 - 8.0;
                let v = if disc { 255.0 - base } else { base } + tex;
                px.push(v.clamp(0.0, 255.0) as u8);
            }
        }
    }
    RgbImage::new(w, h, px).map_err(|e| bad(e.to_string()))
}

fn load_image(path: &PathBuf) -> Result<RgbImage, Refusal> {
    let bytes = std::fs::read(path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
    if bytes.starts_with(&[0xff, 0xd8]) {
        let j = decode_jpeg(&bytes).map_err(|e| bad(format!("{}: {e:?}", path.display())))?;
        RgbImage::new(j.width, j.height, j.rgb).map_err(|e| bad(e.to_string()))
    } else {
        decode_png(&bytes).map_err(|e| bad(format!("{}: {e}", path.display())))
    }
}

struct Opts {
    mmproj: PathBuf,
    images: Vec<PathBuf>,
    sizes: Vec<(u32, u32)>,
    repeat: usize,
    cpu: bool,
}

fn bench(o: &Opts) -> Result<(String, bool), Refusal> {
    let dev = Device::open()?;
    let t = Instant::now();
    let mut tower = MetalVision::open(&dev, &o.mmproj)?;
    let load_s = t.elapsed().as_secs_f64();
    let host = if o.cpu {
        Some(MmprojWeights::open(&o.mmproj).map_err(|e| bad(e.to_string()))?)
    } else {
        None
    };
    eprintln!(
        "tower loaded in {load_s:.1} s ({} MiB)",
        tower.uploaded() >> 20
    );
    let mut cases: Vec<(String, RgbImage)> = Vec::new();
    for p in &o.images {
        cases.push((p.display().to_string(), load_image(p)?));
    }
    for &(w, h) in &o.sizes {
        cases.push((format!("drawn {w}x{h}"), picture(w, h)?));
    }
    let mut pass = true;
    let mut rows = Vec::new();
    for (name, img) in &cases {
        let pre = preprocess_image(tower.spec(), img).map_err(|e| bad(e.to_string()))?;
        let cold = tower.encode(&dev, &pre)?;
        let mut best = cold.clone();
        for _ in 0..o.repeat {
            let r = tower.encode(&dev, &pre)?;
            if r.wall_seconds < best.wall_seconds {
                best = r;
            }
        }
        let mut fields = vec![
            ("image", text(name)),
            ("width", img.width().to_string()),
            ("height", img.height().to_string()),
            ("patches", pre.patch_count().to_string()),
            ("tokens", best.tokens.to_string()),
            ("cold_wall_ms", num(cold.wall_seconds * 1e3)),
            ("gpu_ms", num(best.gpu_seconds * 1e3)),
            ("wall_ms", num(best.wall_seconds * 1e3)),
        ];
        let mut line = format!(
            "{name}: {} patches, {} tokens; cold {:.1} ms, warm gpu {:.1} ms, wall {:.1} ms",
            pre.patch_count(),
            best.tokens,
            cold.wall_seconds * 1e3,
            best.gpu_seconds * 1e3,
            best.wall_seconds * 1e3
        );
        if let Some(h) = &host {
            let t = Instant::now();
            let want = encode_cpu(h, &pre).map_err(|e| bad(e.to_string()))?;
            let cpu_s = t.elapsed().as_secs_f64();
            let (mut dot, mut na, mut nb, mut worst, mut top) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let mut row_min = 1.0_f64;
            for (g, w) in best
                .values
                .chunks(best.dim)
                .zip(want.values().chunks(want.dim()))
            {
                let (mut rd, mut ra, mut rb) = (0.0_f64, 0.0_f64, 0.0_f64);
                for (&x, &y) in g.iter().zip(w) {
                    let (x, y) = (f64::from(x), f64::from(y));
                    rd += x * y;
                    ra += x * x;
                    rb += y * y;
                    worst = worst.max((x - y).abs());
                    top = top.max(y.abs());
                }
                dot += rd;
                na += ra;
                nb += rb;
                row_min = row_min.min(rd / (ra.sqrt() * rb.sqrt()));
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            let ok = cos >= COSINE_MIN
                && row_min >= COSINE_MIN
                && want.values().len() == best.values.len();
            pass &= ok;
            let _ = write!(
                line,
                "; cpu {:.0} ms; cosine {cos:.7} (worst token {row_min:.7}), largest difference {:.2e} of the largest value, pass {ok}",
                cpu_s * 1e3,
                worst / top
            );
            fields.push(("cpu_ms", num(cpu_s * 1e3)));
            fields.push(("cosine", num(cos)));
            fields.push(("cosine_worst_token", num(row_min)));
            fields.push(("max_abs_over_max", num(worst / top)));
            fields.push(("pass", ok.to_string()));
        }
        eprintln!("{line}");
        rows.push(obj(&fields));
    }
    let out = obj(&[
        ("device", text(&dev.name()?)),
        ("mmproj", text(&o.mmproj.display().to_string())),
        ("load_s", num(load_s)),
        ("uploaded_bytes", tower.uploaded().to_string()),
        ("images", format!("[{}]", rows.join(", "))),
        ("pass", pass.to_string()),
    ]);
    Ok((out, pass))
}

/// `vision`.
pub(crate) fn vision_main(args: &[String]) -> ExitCode {
    let mut o = Opts {
        mmproj: PathBuf::new(),
        images: Vec::new(),
        sizes: Vec::new(),
        repeat: 3,
        cpu: false,
    };
    let mut out = None;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        if flag == "--cpu" {
            o.cpu = true;
            continue;
        }
        let Some(v) = it.next().cloned() else {
            eprintln!("{flag} needs a value");
            return ExitCode::from(2);
        };
        let r: Result<(), String> = match flag.as_str() {
            "--mmproj" => {
                o.mmproj = PathBuf::from(v);
                Ok(())
            }
            "--image" => {
                o.images.push(PathBuf::from(v));
                Ok(())
            }
            "--sizes" => v
                .split(',')
                .map(|s| {
                    let (w, h) = s
                        .split_once('x')
                        .ok_or_else(|| format!("--sizes {s}: WxH"))?;
                    Ok((
                        w.parse().map_err(|e| format!("--sizes {s}: {e}"))?,
                        h.parse().map_err(|e| format!("--sizes {s}: {e}"))?,
                    ))
                })
                .collect::<Result<Vec<_>, String>>()
                .map(|s| o.sizes = s),
            "--repeat" => v
                .parse()
                .map(|n| o.repeat = n)
                .map_err(|e| format!("{flag}: {e}")),
            "--out" => {
                out = Some(v);
                Ok(())
            }
            other => Err(format!("unknown flag {other}")),
        };
        if let Err(e) = r {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    }
    if o.mmproj.as_os_str().is_empty() {
        eprintln!("vision needs --mmproj");
        return ExitCode::from(2);
    }
    if o.images.is_empty() && o.sizes.is_empty() {
        o.sizes.push((640, 640));
    }
    report(bench(&o), out.as_deref())
}
