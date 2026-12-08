use anyhow::Result;
use buer_image::rt::{bf16_to_f32, bytes_of, f32_to_bf16, Arg, Gpu};
#[allow(unused_imports)]
use buer_image::rt as _rt;

#[repr(C)]
#[derive(Clone, Copy)]
struct GArgs {
    m: u32,
    n: u32,
    k: u32,
}

fn bench_gemm() -> Result<()> {
    let gpu = Gpu::new()?;
    println!("device: {}", gpu.name());
    let env = |key: &str, d: usize| std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (m, n, k) = (env("M", 4096), env("N", 6144), env("K", 6144));
    let x = gpu.buffer(m * k * 2);
    let w = gpu.buffer(n * k * 2);
    for (i, v) in x.slice_mut::<u16>().iter_mut().enumerate() { *v = f32_to_bf16(((i % 97) as f32 - 48.0) / 200.0) }
    for (i, v) in w.slice_mut::<u16>().iter_mut().enumerate() { *v = f32_to_bf16(((i % 89) as f32 - 44.0) / 200.0) }
    let y = gpu.buffer(m * n * 4);
    let a = GArgs { m: m as u32, n: n as u32, k: k as u32 };
    let flops = 2.0 * m as f64 * n as f64 * k as f64;
    for (name, bm, bn, sg) in [("p_bf16", 64u32, 128u32, 4u32), ("p_bf16_relax", 64, 128, 4), ("p_bf16_out16", 64, 128, 4), ("p_f16_relax", 64, 128, 4), ("p_f16_out16", 64, 128, 4), ("p_i8", 64, 128, 4), ("p_i8_128", 128, 128, 8), ("p_i8_128x64", 128, 64, 4), ("p_i8_64x256", 64, 256, 8), ("p_i8_128x128_4", 128, 128, 4), ("p_i8_64x128_2", 64, 128, 2), ("p_i8_32x128_2", 32, 128, 2), ("p_bf16_i8w", 64, 128, 4), ("p_f16_i8w", 64, 128, 4), ("p_i8_bf16w", 64, 128, 4), ("gemm_f32", 64, 128, 4)] {
        let p = match gpu.pipe(name) { Ok(p) => p, Err(e) => { println!("{name:16} {e}"); continue } };
        let grid = [(n as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1];
        let mut best = f64::MAX;
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct G6 { m: u32, n: u32, k: u32, ldx: u32, ldw: u32, ldy: u32 }
        let g6 = G6 { m: m as u32, n: n as u32, k: k as u32, ldx: k as u32, ldw: k as u32, ldy: n as u32 };
        let bytes = if name.starts_with("gemm") { bytes_of(&g6).to_vec() } else { bytes_of(&a).to_vec() };
        for _ in 0..4 {
            gpu.begin();
            for _ in 0..3 {
                gpu.dispatch(p, &[Arg::from(&x), Arg::from(&w), Arg::from(&y)], &bytes, 3, grid, [32 * sg, 1, 1], 0);
            }
            best = best.min(gpu.finish()? / 3.0);
        }
        println!("{name:16} {:7.2} ms  {:6.1} T(FL)OPS", best, flops / best / 1e9);
    }
    Ok(())
}


fn bench_attn() -> Result<()> {
    use buer_image::ops::{Batch, Ops, M};
    use buer_image::rt::Arg;
    let ops = Ops::new()?;
    let g = &ops.gpu;
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (l, h, hkv) = (env("L", 4126), env("H", 48), env("HKV", 12));
    let ld = (h + 2 * hkv) * 128;
    let qkv: Vec<u16> = (0..l * ld).map(|i| f32_to_bf16((((i * 2654435761) % 1000) as f32 / 1000.0 - 0.5) * 3.0)).collect();
    let qb = g.upload(&qkv);
    let gb = g.buffer(l * h * 128 * 2);
    let ob = g.buffer(l * h * 128 * 2);
    let ob2 = g.buffer(l * h * 128 * 2);
    let flops = 4.0 * (l * l) as f64 * 128.0 * h as f64;
    let mut best = f64::MAX;
    for _ in 0..5 {
        g.begin();
        let b = M::bf16(&qb, ld);
        ops.attn(b, b.col(h * 128), b.col((h + hkv) * 128), M::bf16(&ob, h * 128), None, l, l, h, hkv, Batch::default());
        best = best.min(g.finish()?);
    }
    println!("attn_fwd          {best:.2} ms  {:.1} TFLOPS", flops / best / 1e9);
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct A { lq: u32, lk: u32, h: u32, hkv: u32, ldq: u32, ldk: u32, ldv: u32, ldo: u32, ldg: u32, scale: f32, gate: u32, causal: u32, bq: u32, bk: u32, bo: u32 }
    let a = A { lq: l as u32, lk: l as u32, h: h as u32, hkv: hkv as u32, ldq: ld as u32, ldk: ld as u32, ldv: ld as u32, ldo: (h * 128) as u32, ldg: (h * 128) as u32, scale: 1.0 / (128f32).sqrt(), gate: 0, causal: 0, bq: 0, bk: 0, bo: 0 };
    for (name, rows, sgs) in [("attn_64_64_4", 64u32, 4u32), ("attn_32_128_4", 32, 4)] {
        let p = match g.pipe(name) { Ok(p) => p, Err(e) => { println!("{name} {e}"); continue } };
        let mut best = f64::MAX;
        for _ in 0..5 {
            g.begin();
            g.dispatch(p, &[Arg(&qb, 0), Arg(&qb, h * 128 * 2), Arg(&qb, (h + hkv) * 128 * 2), Arg(&ob2, 0), Arg(&gb, 0)], bytes_of(&a), 5, [(l as u32).div_ceil(rows), h as u32, 1], [32 * sgs, 1, 1], 0);
            best = best.min(g.finish()?);
        }
        let (x, y) = (ob.slice::<u16>(), ob2.slice::<u16>());
        let maxd = x.iter().zip(y).map(|(a, b)| (bf16_to_f32(*a) - bf16_to_f32(*b)).abs()).fold(0f32, f32::max);
        println!("{name:16}  {best:.2} ms  {:.1} TFLOPS  max diff vs attn_fwd {maxd:.4}", flops / best / 1e9);
    }
    Ok(())
}

fn read_f32(p: &std::path::Path) -> Result<Vec<f32>> {
    let b = std::fs::read(p)?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn compare(name: &str, got: &[f32], want: &[f32]) {
    let n = got.len().min(want.len());
    let (mut num, mut den, mut dot, mut gg, mut maxe) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for i in 0..n {
        let (g, w) = (got[i] as f64, want[i] as f64);
        num += (g - w) * (g - w);
        den += w * w;
        dot += g * w;
        gg += g * g;
        maxe = maxe.max((g - w).abs());
    }
    println!("{name:10} n={n:8} (got {} want {})  rel l2 {:.4}  cos {:.6}  max abs {:.4}", got.len(), want.len(), (num / den.max(1e-30)).sqrt(), dot / (gg.sqrt() * den.sqrt()).max(1e-30), maxe);
}

/// Compare every stage with the diffusers reference written by ref_krea2.py.
fn krea2_check(dir: &str, prompt: &str, w: usize, h: usize) -> Result<()> {
    use buer_image::krea2::*;
    let dir = std::path::Path::new(dir);
    let root = find_snapshot().ok_or_else(|| anyhow::anyhow!("Krea 2 Turbo is not in the Hugging Face cache"))?;
    let mut k = Krea2::new(&root)?;
    k.int8 = std::env::var_os("INT8").is_some();
    println!("sigmas {:?}", sigmas(8, 1.15));
    let t = std::time::Instant::now();
    k.te = Some(TextEncoder::load(&k.ops, &root)?);
    println!("text encoder loaded in {:.1}s", t.elapsed().as_secs_f64());
    let te = k.te.as_ref().unwrap();
    let ids = te.ids(prompt);
    let t = std::time::Instant::now();
    let (taps, lt) = te.encode(&k.ops, &ids)?;
    println!("encoded {} tokens ({lt} kept) in {:.0} ms", ids.len(), t.elapsed().as_secs_f64() * 1e3);
    let tv: Vec<f32> = taps.slice::<u16>().iter().map(|&b| buer_image::rt::bf16_to_f32(b)).collect();
    let want = read_f32(&dir.join("taps.f32"))?;
    for tap in [0usize, 5, 11] {
        let g: Vec<f32> = (0..lt).flat_map(|t| tv[(t * 12 + tap) * 2560..(t * 12 + tap + 1) * 2560].to_vec()).collect();
        let wv: Vec<f32> = (0..lt).flat_map(|t| want[(t * 12 + tap) * 2560..(t * 12 + tap + 1) * 2560].to_vec()).collect();
        compare(&format!("tap {tap}"), &g, &wv);
    }
    k.te = None;
    let t = std::time::Instant::now();
    k.load_transformer(&mut |_, _| {})?;
    println!("transformer loaded in {:.1}s", t.elapsed().as_secs_f64());
    let taps = if std::env::var_os("REF_TAPS").is_some() {
        let r: Vec<u16> = want.iter().map(|&x| buer_image::rt::f32_to_bf16(x)).collect();
        k.ops.gpu.upload(&r)
    } else {
        taps
    };
    let txt = k.tr.as_ref().unwrap().text(&k.ops, &taps, lt)?;
    compare("txt", &txt.slice::<f32>()[..lt * 6144], &read_f32(&dir.join("txt.f32"))?);
    if let Some(d) = std::env::var_os("BUER_IMAGE_DUMP") {
        for n in ["lw1", "proj", "ref0", "ref1"] {
            compare(n, &read_f32(&std::path::Path::new(&d).join(format!("{n}.f32")))?, &read_f32(&dir.join(format!("{n}.f32")))?);
        }
    }
    let g = Gen { prompt: prompt.into(), width: w, height: h, steps: 8, seed: 0, latents: Some(read_f32(&dir.join("latents0.f32"))?), images: vec![], cond_res: 0 };
    let v0 = read_f32(&dir.join("v0.f32"))?;
    let (x, ms) = k.denoise(&g, &txt, lt, &mut |s, _, _, v| if s == 0 { compare("v0", v, &v0) })?;
    compare("latents8", &x, &read_f32(&dir.join("latents8.f32"))?);
    k.tr = None;
    let t = std::time::Instant::now();
    let dec = buer_image::vae::Decoder::load(&k.ops, &root.join("vae"))?;
    println!("vae loaded in {:.1}s", t.elapsed().as_secs_f64());
    let ref8 = read_f32(&dir.join("latents8.f32"))?;
    let z = unpack(&ref8, h / 16, w / 16);
    let t = std::time::Instant::now();
    let img = dec.decode(&k.ops, &z, h / 8, w / 8)?;
    println!("decoded in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    compare("decoded", &img, &read_f32(&dir.join("decoded.f32"))?);
    buer_image::vae::write_png(&dir.join("ours_vae_of_ref.png"), &buer_image::vae::to_rgb8(&img, h, w), w, h)?;
    let z = unpack(&x, h / 16, w / 16);
    let img = dec.decode(&k.ops, &z, h / 8, w / 8)?;
    buer_image::vae::write_png(&dir.join("ours.png"), &buer_image::vae::to_rgb8(&img, h, w), w, h)?;
    println!("step ms {:?}", ms.iter().map(|m| m.round()).collect::<Vec<_>>());
    Ok(())
}

/// Compare every stage with the diffusers reference written by ref_qwen21.py.
fn qwen_check(dir: &str, prompt: &str, w: usize, h: usize) -> Result<()> {
    use buer_image::qwen_image::*;
    let dir = std::path::Path::new(dir);
    let root = find_snapshot().ok_or_else(|| anyhow::anyhow!("Qwen-Image 2.1 is not in the Hugging Face cache"))?;
    let mut k = QwenImage::new(&root)?;
    k.int8 = std::env::var_os("INT8").is_some();
    let steps: usize = std::env::var("STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let t = std::time::Instant::now();
    let (enc, lt) = k.encode_text(prompt)?;
    println!("text encoded ({lt} tokens) in {:.1}s incl. load", t.elapsed().as_secs_f64());
    let (ids, drop) = k.ids(prompt)?;
    println!("ids {} drop {drop}: {:?}", ids.len(), &ids[drop..]);
    let ev: Vec<f32> = enc.slice::<u16>()[..lt * 4096].iter().map(|&b| buer_image::rt::bf16_to_f32(b)).collect();
    compare("enc", &ev, &read_f32(&dir.join("enc.f32"))?);
    buer_image::krea2::dump("enc", &ev);
    k.te = None;
    let enc = if std::env::var_os("REF_ENC").is_some() {
        let r: Vec<u16> = read_f32(&dir.join("enc.f32"))?.iter().map(|&x| buer_image::rt::f32_to_bf16(x)).collect();
        k.ops.gpu.upload(&r)
    } else {
        enc
    };
    let t = std::time::Instant::now();
    k.load_transformer(&mut |_, _| {})?;
    println!("transformer loaded in {:.1}s", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    let pre = k.prefix(&enc, lt)?;
    println!("prefix in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let g = buer_image::krea2::Gen { prompt: prompt.into(), width: w, height: h, steps, seed: 0, latents: Some(read_f32(&dir.join("latents0.f32"))?), images: vec![], cond_res: 0 };
    let v0 = read_f32(&dir.join("v0.f32"))?;
    let (x, ms) = k.denoise(&g, &pre, &mut |s, _, _, v| if s == 0 { compare("v0", v, &v0) })?;
    compare("latentsN", &x, &read_f32(&dir.join("latentsN.f32"))?);
    k.tr = None;
    let dec = buer_image::vae::Decoder::load(&k.ops, &root.join("vae"))?;
    let (gh, gw) = (h / 16, w / 16);
    let t = std::time::Instant::now();
    let img = dec.decode(&k.ops, &unpack(&read_f32(&dir.join("latentsN.f32"))?, gh, gw), gh, gw)?;
    println!("decoded in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    compare("decoded", &img, &read_f32(&dir.join("decoded.f32"))?);
    buer_image::vae::save(&dir.join("ours_vae_of_ref.png"), &img, h, w, dec.out_channels())?;
    let img = dec.decode(&k.ops, &unpack(&x, gh, gw), gh, gw)?;
    buer_image::vae::save(&dir.join("ours.png"), &img, h, w, dec.out_channels())?;
    println!("step ms {:?}", ms.iter().map(|m| m.round()).collect::<Vec<_>>());
    Ok(())
}

/// buer-image qwen-edit-check DUMP_DIR IMAGE PROMPT RES: every edit stage against the dumps of
/// ref_edit.py (diffusers, bf16): preprocessing, vision tower, text encoder, VAE encoder, v0
/// and the 4-step latents.
fn qwen_edit_check(dir: &str, image: &str, prompt: &str, res: usize) -> Result<()> {
    use buer_image::qwen_image::*;
    let dir = std::path::Path::new(dir);
    let f = |b: &buer_image::rt::Buf, n: usize| buer_image::vision::rows_f32(b, n);
    let root = find_snapshot().ok_or_else(|| anyhow::anyhow!("no Qwen-Image 2.1 snapshot"))?;
    let mut k = QwenImage::new(&root)?;
    let img = buer_image::image::load(std::path::Path::new(image))?;
    let (w, h) = buer_image::image::dimensions((res * res) as f64, img.w as f64 / img.h as f64);
    let c = buer_image::image::resize(&img, w, h);
    let want = std::fs::read(dir.join("resized.u8"))?;
    let diff = c.px.iter().zip(&want).filter(|(a, b)| a != b).count();
    println!("resized {w}x{h}: {diff} of {} bytes differ", want.len());
    let rgb = buer_image::image::over_white(&c);
    let order = buer_image::vision::patch_order(h / 16, w / 16);
    let pv: Vec<f32> = buer_image::vision::patchify(&rgb, h, w, &order).iter().map(|&v| buer_image::rt::bf16_to_f32(v)).collect();
    compare("pixels", &pv, &read_f32(&dir.join("pixel_values.f32"))?);
    let t = std::time::Instant::now();
    let vis = buer_image::vision::Vision::load(&k.ops, &root)?;
    println!("vision loaded in {:.1}s", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    let fe = vis.encode(&k.ops, &rgb, h, w)?;
    println!("vision encoded {} tokens in {:.0} ms", fe.n, t.elapsed().as_secs_f64() * 1e3);
    compare("vis", &f(&fe.embeds, fe.n * 4096), &read_f32(&dir.join("vis.f32"))?);
    for (i, d) in fe.deep.iter().enumerate() {
        compare(&format!("deep{i}"), &f(d, fe.n * 4096), &read_f32(&dir.join(format!("deep{i}.f32")))?);
    }
    drop(vis);
    let t = std::time::Instant::now();
    let et = k.encode_edit(prompt, std::slice::from_ref(&c))?;
    println!("edit prompt encoded ({} rows, slots {:?}) in {:.1}s incl. loads", et.lt, et.slots, t.elapsed().as_secs_f64());
    let (ours, want) = (f(&et.enc, et.lt * 4096), read_f32(&dir.join("enc.f32"))?);
    compare("enc", &ours, &want);
    let text = |v: &[f32]| -> Vec<f32> { v.chunks(4096).enumerate().filter(|(r, _)| !et.slots.iter().any(|&(s, n)| *r >= s && *r < s + n)).flat_map(|(_, c)| c.to_vec()).collect() };
    compare("enc text", &text(&ours), &text(&want));
    k.te = None;
    k.vision = None;
    let t = std::time::Instant::now();
    let conds = k.encode_conds(std::slice::from_ref(&c))?;
    println!("VAE encoded in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    compare("cond", &conds[0].0, &read_f32(&dir.join("cond.f32"))?);
    let conds = if std::env::var_os("REF_COND").is_some() { vec![(read_f32(&dir.join("cond.f32"))?, h / 16, w / 16)] } else { conds };
    let enc = if std::env::var_os("REF_ENC").is_some() {
        let r: Vec<u16> = read_f32(&dir.join("enc.f32"))?.iter().map(|&x| buer_image::rt::f32_to_bf16(x)).collect();
        k.ops.gpu.upload(&r)
    } else {
        et.enc
    };
    let et = EditText { enc, lt: et.lt, slots: et.slots };
    k.vae_enc = None;
    k.load_transformer(&mut |_, _| {})?;
    let runs = QwenImage::edit_runs(&et, &conds)?;
    let t = std::time::Instant::now();
    let pre = k.prefix_runs(&et.enc, et.lt, &runs)?;
    println!("prefix {} rows (frame {}) in {:.0} ms", pre.lt, pre.frame, t.elapsed().as_secs_f64() * 1e3);
    let g = buer_image::krea2::Gen { prompt: prompt.into(), width: w, height: h, steps: 4, seed: 0, latents: Some(read_f32(&dir.join("latents0.f32"))?), images: vec![], cond_res: 0 };
    let v0 = read_f32(&dir.join("v0.f32"))?;
    let (x, ms) = k.denoise(&g, &pre, &mut |s, _, _, v| if s == 0 { compare("v0", v, &v0) })?;
    compare("latentsN", &x, &read_f32(&dir.join("latentsN.f32"))?);
    println!("step ms {:?}", ms.iter().map(|m| m.round()).collect::<Vec<_>>());
    k.tr = None;
    let dec = buer_image::vae::Decoder::load(&k.ops, &root.join("vae"))?;
    let (gh, gw) = (h / 16, w / 16);
    let img = dec.decode(&k.ops, &unpack(&x, gh, gw), gh, gw)?;
    buer_image::vae::save(&dir.join("ours.png"), &img, h, w, dec.out_channels())?;
    Ok(())
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn parse_gen(args: &[String], default_steps: usize) -> Result<buer_image::krea2::Gen> {
    let prompt = arg(args, "--prompt").ok_or_else(|| anyhow::anyhow!("--prompt is required"))?;
    let (w, h) = match arg(args, "--size") {
        Some(s) => {
            let (a, b) = s.split_once('x').ok_or_else(|| anyhow::anyhow!("--size WxH"))?;
            (a.parse()?, b.parse()?)
        }
        None if args.iter().any(|a| a == "--image") => (0, 0), // from the image
        None => (1024, 1024),
    };
    let steps = arg(args, "--steps").map(|s| s.parse()).transpose()?.unwrap_or(default_steps);
    let seed = arg(args, "--seed").map(|s| s.parse()).transpose()?.unwrap_or_else(random_seed);
    let images = args.windows(2).filter(|p| p[0] == "--image").map(|p| std::path::PathBuf::from(&p[1])).collect();
    Ok(buer_image::krea2::Gen { prompt, width: w, height: h, steps, seed, latents: None, images, cond_res: 0 })
}

fn random_seed() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64 % 1_000_000_007).unwrap_or(0)
}

fn model_root(args: &[String]) -> Result<std::path::PathBuf> {
    match arg(args, "--model-dir") {
        Some(p) => Ok(std::path::PathBuf::from(p)),
        None => buer_image::krea2::find_snapshot().ok_or_else(|| anyhow::anyhow!("Krea 2 Turbo is not in the Hugging Face cache (hf download krea/Krea-2-Turbo)")),
    }
}

/// buer-image krea2 --prompt TEXT [--size WxH] [--steps 8] [--seed N] [--out PATH]
fn krea2_generate(args: &[String]) -> Result<()> {
    let g = parse_gen(args, 8)?;
    let out = std::path::PathBuf::from(arg(args, "--out").unwrap_or_else(|| "krea2.png".into()));
    let t = std::time::Instant::now();
    let mut k = buer_image::krea2::Krea2::new(&model_root(args)?)?;
    k.low_memory = !args.iter().any(|a| a == "--keep");
    k.int8 = args.iter().any(|a| a == "--int8");
    eprintln!("{} · {}x{} · {} steps · seed {}", k.ops.gpu.name(), g.width, g.height, g.steps, g.seed);
    let r = k.generate(&g, &out, &mut |s, n| eprint!("\rstep {}/{n}", s + 1))?;
    eprintln!("\rload {:.1}s · text {:.2}s · denoise {:.1}s ({:.0} ms/step) · decode {:.2}s · total {:.1}s", r.load, r.text, r.denoise, r.steps_ms.iter().skip(1).sum::<f64>() / (r.steps_ms.len().max(2) - 1) as f64, r.decode, t.elapsed().as_secs_f64());
    println!("{}", out.display());
    Ok(())
}

/// buer-image qwen-image --prompt TEXT [--image PATH ...] [--size WxH] [--steps 40] [--seed N] [--out PATH] [--int8]
/// With --image the prompt edits that image (several: they are all shown to the model, the
/// last one sets the default size).
fn qwen_generate(args: &[String]) -> Result<()> {
    let g = parse_gen(args, buer_image::qwen_image::DEFAULT_STEPS)?;
    let out = std::path::PathBuf::from(arg(args, "--out").unwrap_or_else(|| "qwen-image.png".into()));
    let root = match arg(args, "--model-dir") {
        Some(p) => std::path::PathBuf::from(p),
        None => buer_image::qwen_image::find_snapshot().ok_or_else(|| anyhow::anyhow!("Qwen-Image 2.1 is not in the Hugging Face cache (hf download Qwen/Qwen-Image-2.1)"))?,
    };
    let t = std::time::Instant::now();
    let mut k = buer_image::qwen_image::QwenImage::new(&root)?;
    k.low_memory = !args.iter().any(|a| a == "--keep");
    k.int8 = args.iter().any(|a| a == "--int8");
    eprintln!("{} · {}x{} · {} steps · seed {}{}", k.ops.gpu.name(), g.width, g.height, g.steps, g.seed, if g.images.is_empty() { String::new() } else { format!(" · editing {} image(s)", g.images.len()) });
    let r = k.generate(&g, &out, &mut |s, n| eprint!("\rstep {}/{n}", s + 1))?;
    eprintln!("\r{}x{} · load {:.1}s · text {:.2}s · denoise {:.1}s ({:.0} ms/step) · decode {:.2}s · total {:.1}s", r.width, r.height, r.load, r.text, r.denoise, r.steps_ms.iter().skip(1).sum::<f64>() / (r.steps_ms.len().max(2) - 1) as f64, r.decode, t.elapsed().as_secs_f64());
    println!("{}", out.display());
    Ok(())
}

/// buer-image bench-qwen [SIZE] [STEPS] [TEXT_TOKENS]: Qwen-Image 2.1 DiT timing with random
/// weights of the real shapes (INT8=1 for W8A8).
fn bench_qwen(args: &[String]) -> Result<()> {
    use buer_image::qwen_image::*;
    let size: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(1024);
    let steps: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(3);
    let lt: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(64);
    let mut k = QwenImage::new(std::path::Path::new("/nonexistent"))?;
    let int8 = std::env::var_os("INT8").is_some();
    let t = std::time::Instant::now();
    k.tr = Some(Transformer::synthetic(&k.ops, int8)?);
    println!("synthetic DiT ({}) built in {:.1}s", if int8 { "int8" } else { "bf16" }, t.elapsed().as_secs_f64());
    let enc: Vec<u16> = (0..lt * 4096).map(|i| buer_image::rt::f32_to_bf16(((i * 7919) % 1000) as f32 / 1000.0 - 0.5)).collect();
    let enc = k.ops.gpu.upload(&enc);
    let t = std::time::Instant::now();
    let pre = k.prefix(&enc, lt)?;
    println!("prefix ({lt} tokens): {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let g = buer_image::krea2::Gen { prompt: String::new(), width: size, height: size, steps, seed: 1, latents: None, images: vec![], cond_res: 0 };
    let (_, ms) = k.denoise(&g, &pre, &mut |_, _, _, _| {})?;
    let n = (size / 16) * (size / 16);
    let flops = 32.0 * (2.0 * n as f64 * (3.0 * 4096.0 * 4096.0 + 4096.0 * 4096.0 + 3.0 * 4096.0 * 12288.0) + 4.0 * n as f64 * (n + lt) as f64 * 4096.0);
    for m in &ms {
        println!("step {m:.0} ms  ({:.1} TFLOPS effective)", flops / m / 1e9);
    }
    Ok(())
}

/// Per-op timing of one Qwen-Image 2.1 block at 1024² (int8 linears).
fn prof_qwen() -> Result<()> {
    use buer_image::ops::{Act, Batch, Ops, M};
    use buer_image::rt::Arg;
    let ops = Ops::new()?;
    let g = &ops.gpu;
    let (n, lt, d, ff) = (4096usize, 64usize, 4096usize, 12288usize);
    let big = |b: usize| g.buffer(b);
    let x = big(n * d * 4);
    let nb = big(n * d * 2);
    let qkv = big((n + lt) * 3 * d * 2);
    let a = big(n * d * 2);
    let gu = big(n * 2 * ff * 2);
    let sm = big(n * ff * 2);
    let xq = big(n * ff);
    let sx = big(n * 4);
    let w = big(2 * ff * d);
    let ws = big(2 * ff * 4);
    let sc = g.upload(&vec![0.1f32; 4 * d]);
    let cs = g.upload(&vec![1f32; n * 64]);
    let nq = g.upload(&vec![1f32; 128]);
    let time = |name: &str, flops: f64, f: &dyn Fn()| {
        let mut best = f64::MAX;
        for _ in 0..5 {
            g.begin();
            let t = std::time::Instant::now();
            for _ in 0..4 {
                f();
            }
            g.finish().unwrap();
            best = best.min(t.elapsed().as_secs_f64() / 4.0);
        }
        println!("{name:22} {:7.2} ms  {}", best * 1e3, if flops > 0.0 { format!("{:.1} T/s", flops / best / 1e12) } else { String::new() });
        best
    };
    let mut tot = 0.0;
    let q8 = |m: usize, nn: usize, k: usize, xin: &buer_image::rt::Buf, y: M| {
        ops.quant_rows(M::bf16(xin, k), M::i8(&xq, k), Arg(&sx, 0), m, k);
        ops.gemm_q8(M::i8(&xq, k), Arg(&sx, 0), M::i8(&w, k), Arg(&ws, 0), y, m, nn, k);
    };
    tot += time("layernorm", 0.0, &|| ops.layernorm(M::f32(&x, d), M::bf16(&nb, d), n, d, 1e-6, Some(Arg(&sc, 0))));
    tot += time("quant_rows k=4096", 0.0, &|| ops.quant_rows(M::bf16(&nb, d), M::i8(&xq, d), Arg(&sx, 0), n, d));
    tot += time("gemm_q8 qkv", 2.0 * (n * 3 * d * d) as f64, &|| ops.gemm_q8(M::i8(&xq, d), Arg(&sx, 0), M::i8(&w, d), Arg(&ws, 0), M::bf16(&qkv, 3 * d).row(lt), n, 3 * d, d));
    tot += time("qk_norm_rope", 0.0, &|| ops.qk_norm_rope(M::bf16(&qkv, 3 * d).row(lt), &nq, &nq, Some((&cs, &cs)), n, 32, 32, 1e-6, false, true));
    tot += time("copy kv prefix", 0.0, &|| ops.copy(M::bf16(&a, 2 * d), M::bf16(&qkv, 3 * d).col(d), lt, 2 * d));
    let q = M::bf16(&qkv, 3 * d);
    tot += time("attention", 4.0 * (n * (n + lt) * d) as f64, &|| ops.attn(q.row(lt), q.col(d), q.col(2 * d), M::bf16(&a, d), None, n, n + lt, 32, 32, Batch::default()));
    tot += time("out (quant+gemm)", 2.0 * (n * d * d) as f64, &|| q8(n, d, d, &a, M::bf16(&nb, d)));
    tot += time("residual", 0.0, &|| ops.residual(M::f32(&x, d), M::bf16(&nb, d), Some(Arg(&sc, 0)), n, d));
    tot += time("layernorm", 0.0, &|| ops.layernorm(M::f32(&x, d), M::bf16(&nb, d), n, d, 1e-6, Some(Arg(&sc, 0))));
    tot += time("gu (quant+gemm)", 2.0 * (n * 2 * ff * d) as f64, &|| q8(n, 2 * ff, d, &nb, M::bf16(&gu, 2 * ff)));
    tot += time("silu_mul", 0.0, &|| ops.silu_mul(M::bf16(&gu, 2 * ff), M::bf16(&sm, ff), n, ff));
    tot += time("quant_rows k=12288", 0.0, &|| ops.quant_rows(M::bf16(&sm, ff), M::i8(&xq, ff), Arg(&sx, 0), n, ff));
    tot += time("gemm_q8 down", 2.0 * (n * d * ff) as f64, &|| ops.gemm_q8(M::i8(&xq, ff), Arg(&sx, 0), M::i8(&w, ff), Arg(&ws, 0), M::bf16(&nb, d), n, d, ff));
    tot += time("residual", 0.0, &|| ops.residual(M::f32(&x, d), M::bf16(&nb, d), Some(Arg(&sc, 0)), n, d));
    let _ = Act::None;
    println!("block total {:.1} ms → ×32 = {:.0} ms/step", tot * 1e3, tot * 32e3);
    Ok(())
}

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("bench-gemm") | None => bench_gemm(),
        Some("bench-attn") => bench_attn(),
        Some("prof-qwen") => prof_qwen(),
        Some("vae-check") => {
            // vae-check <model root> <dir with z.f32 and decoded.f32> <gh> <gw>
            let a: Vec<String> = std::env::args().collect();
            let ops = buer_image::ops::Ops::new()?;
            let dec = buer_image::vae::Decoder::load(&ops, &std::path::Path::new(&a[2]).join("vae"))?;
            let dir = std::path::Path::new(&a[3]);
            let (gh, gw): (usize, usize) = (a[4].parse()?, a[5].parse()?);
            let z = read_f32(&dir.join("z.f32"))?;
            let img = dec.decode(&ops, &z, gh, gw)?;
            let t = std::time::Instant::now();
            let img2 = dec.decode(&ops, &z, gh, gw)?;
            println!("decode {}x{} → {}x{} ×{} ch: {:.0} ms", gh, gw, gh * dec.scale(), gw * dec.scale(), dec.out_channels(), t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(img, img2);
            let want = read_f32(&dir.join("decoded.f32"))?;
            compare("decoded", &img, &want);
            let px = img.len() / dec.out_channels();
            for c in 0..dec.out_channels() {
                compare(&format!("channel {c}"), &img[c * px..(c + 1) * px], &want[c * px..(c + 1) * px]);
            }
            let s = dec.scale();
            buer_image::vae::save(&dir.join("ours.png"), &img, gh * s, gw * s, dec.out_channels())?;
            Ok(())
        }
        Some("bench-qwen") => bench_qwen(&std::env::args().collect::<Vec<_>>()),
        Some("bench-read") => {
            use rayon::prelude::*;
            use std::os::unix::fs::FileExt;
            let a: Vec<String> = std::env::args().collect();
            let f = std::fs::File::open(&a[2])?;
            if std::env::var_os("NOCACHE").is_some() {
                unsafe {
                    use std::os::fd::AsRawFd;
                    libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1);
                }
            }
            let len = f.metadata()?.len() as usize;
            let gpu = buer_image::rt::Gpu::new()?;
            for _ in 0..2 {
                let n = len.min(4 << 30);
                let t = std::time::Instant::now();
                let b = gpu.buffer(n);
                let ta = t.elapsed().as_secs_f64();
                let dst = b.slice_mut::<u8>();
                dst.par_chunks_mut(8 << 20).enumerate().for_each(|(i, c)| f.read_exact_at(c, (i * (8 << 20)) as u64).unwrap());
                println!("metal buffer: alloc {:.3}s, total {:.2} GB/s", ta, n as f64 / t.elapsed().as_secs_f64() / 1e9);
                let t = std::time::Instant::now();
                let st = buer_image::st::SafeTensors::open(&[std::path::PathBuf::from(&a[2])])?;
                let mut tot = 0usize;
                let mut names: Vec<_> = st.tensors.keys().cloned().collect();
                names.sort();
                for nm in names.iter().take(40) {
                    let i = st.info(nm)?.clone();
                    if i.dtype != buer_image::st::Dt::BF16 { continue; }
                    let b = gpu.buffer(i.len);
                    st.read_bf16(nm, b.slice_mut::<u16>())?;
                    tot += i.len;
                }
                println!("read_bf16 x40: {:.2} GB/s ({} MB)", tot as f64 / t.elapsed().as_secs_f64() / 1e9, tot >> 20);
            }
            for ch in [1usize << 20, 4 << 20, 16 << 20] {
                for threads in [4usize, 8, 16] {
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
                    let mut buf = vec![0u8; len.min(4 << 30)];
                    let t = std::time::Instant::now();
                    pool.install(|| buf.par_chunks_mut(ch).enumerate().for_each(|(i, c)| f.read_exact_at(c, (i * ch) as u64).unwrap()));
                    println!("chunk {:3} MB threads {threads:2}: {:.2} GB/s", ch >> 20, buf.len() as f64 / t.elapsed().as_secs_f64() / 1e9);
                }
            }
            Ok(())
        }
        Some("krea2") => krea2_generate(&std::env::args().collect::<Vec<_>>()),
        Some("qwen-image") => qwen_generate(&std::env::args().collect::<Vec<_>>()),
        Some("qwen-image-check") => {
            let a: Vec<String> = std::env::args().collect();
            qwen_check(&a[2], &a[3], a[4].parse()?, a[5].parse()?)
        }
        Some("qwen-edit-check") => {
            let a: Vec<String> = std::env::args().collect();
            qwen_edit_check(&a[2], &a[3], &a[4], a[5].parse()?)
        }
        Some("serve") => buer_image::serve::run(&std::env::args().collect::<Vec<_>>()[2..]),
        Some("krea2-check") => {
            let a: Vec<String> = std::env::args().collect();
            krea2_check(&a[2], &a[3], a[4].parse()?, a[5].parse()?)
        }
        Some("tokenize") => {
            let a: Vec<String> = std::env::args().collect();
            let t = buer_image::tokenizer::Tokenizer::load(std::path::Path::new(&a[2]))?;
            for s in &a[3..] {
                println!("{}", t.encode(s).iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
            }
            Ok(())
        }
        Some(o) => anyhow::bail!("unknown command {o}"),
    }
}
