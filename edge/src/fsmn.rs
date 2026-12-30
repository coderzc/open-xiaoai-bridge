// Streaming FunASR FSMN-CTC probe, 16 kHz mono signed little-endian PCM.
use std::{collections::VecDeque, f32::consts::TAU};

fn floats(data: &mut &[u8], n: usize) -> Vec<f32> {
    let (bytes, tail) = data.split_at(n * 4);
    *data = tail;
    bytes
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
// ARMv7 NEON: multiply signed bytes and widen pair sums before accumulating.
#[cfg(all(target_arch = "arm", feature = "neon"))]
core::arch::global_asm!(
    r#"
.syntax unified
.fpu neon
.text
.arm
.align 2
.global dot16
.type dot16,%function
dot16:
    veor q8,q8,q8
1:
    vld1.8 {{d0,d1}}, [r0]!
    vld1.8 {{d2,d3}}, [r1]!
    vmull.s8 q9,d0,d2
    vmull.s8 q10,d1,d3
    vpadal.s16 q8,q9
    vpadal.s16 q8,q10
    subs r2,r2,#1
    bne 1b
    vadd.i32 d0,d16,d17
    vpadd.i32 d0,d0,d0
    vmov.32 r0,d0[0]
    bx lr
"#
);
fn dot(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    let (sum, n) = (0, 0);
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let (sum, n) = if a.len() >= 16 {
        extern "C" {
            fn dot16(a: *const i8, b: *const i8, blocks: usize) -> i32;
        }
        // Both inputs contain at least blocks * 16 signed bytes.
        let blocks = a.len() / 16;
        (
            unsafe { dot16(a.as_ptr(), b.as_ptr(), blocks) },
            blocks * 16,
        )
    } else {
        (sum, n)
    };
    sum + a[n..]
        .iter()
        .zip(&b[n..])
        .map(|(&x, &y)| x as i32 * y as i32)
        .sum::<i32>()
}
struct Matrix {
    weights: Vec<i8>,
    scale: Vec<f32>,
    bias: Vec<f32>,
}
impl Matrix {
    fn read(data: &mut &[u8], rows: usize, cols: usize, bias: bool) -> Self {
        let mut weights = Vec::with_capacity(rows * cols);
        let mut scale = Vec::new();
        for _ in 0..rows {
            scale.push(floats(data, 1)[0]);
            weights.extend(data[..cols].iter().map(|&v| v as i8));
            *data = &data[cols..];
        }
        Self {
            weights,
            scale,
            bias: if bias {
                floats(data, rows)
            } else {
                vec![0.; rows]
            },
        }
    }
    fn apply(&self, x: &[f32], relu: bool) -> Vec<f32> {
        let scale = x.iter().map(|v| v.abs()).fold(1e-8, f32::max) / 127.;
        let q: Vec<i8> = x.iter().map(|v| (v / scale).round() as i8).collect();
        self.weights
            .chunks_exact(x.len())
            .enumerate()
            .map(|(i, row)| {
                let sum: i32 = dot(row, &q);
                let v = sum as f32 * scale * self.scale[i] + self.bias[i];
                if relu {
                    v.max(0.)
                } else {
                    v
                }
            })
            .collect()
    }
}
struct Block {
    proj: Matrix,
    left: Vec<f32>,
    right: Vec<f32>,
    affine: Matrix,
    history: VecDeque<Vec<f32>>,
}
impl Block {
    fn read(data: &mut &[u8]) -> Self {
        Self {
            proj: Matrix::read(data, 128, 250, false),
            left: floats(data, 1280),
            right: floats(data, 256),
            affine: Matrix::read(data, 250, 128, true),
            history: VecDeque::from(vec![vec![0.; 128]; 9]),
        }
    }
    fn push(&mut self, x: &[f32]) -> Option<Vec<f32>> {
        self.history.push_back(self.proj.apply(x, false));
        if self.history.len() < 12 {
            return None;
        }
        let mut h = self.history[9].clone();
        for (j, f) in self.history.iter().enumerate() {
            for (i, v) in h.iter_mut().enumerate() {
                *v += f[i]
                    * if j < 10 {
                        self.left[10 * i + j]
                    } else {
                        self.right[2 * i + j - 10]
                    };
            }
        }
        self.history.pop_front();
        Some(self.affine.apply(&h, true))
    }
}

struct Fbank {
    window: Vec<f32>,
    twiddle: Vec<(f32, f32)>,
    filters: Vec<(usize, usize, f32)>,
}
impl Fbank {
    fn new() -> Self {
        let mel = |hz: f32| (1. + hz / 700.).ln();
        let mut filters = vec![];
        for k in 1..256 {
            let m = (mel(k as f32 * 31.25) - mel(20.)) / (mel(8000.) - mel(20.)) * 81.;
            let b = m.floor() as usize;
            if b > 0 && b <= 80 {
                filters.push((k, b - 1, 1. - m.fract()))
            }
            if b < 80 {
                filters.push((k, b, m.fract()))
            }
        }
        Self {
            window: (0..400)
                .map(|i| 0.54 - 0.46 * (TAU * i as f32 / 399.).cos())
                .collect(),
            twiddle: (0..256)
                .map(|i| (-TAU * i as f32 / 512.).sin_cos())
                .collect(),
            filters,
        }
    }
    fn extract(&self, x: &[f32]) -> [f32; 80] {
        let mut a = [(0f32, 0f32); 512];
        let mean = x.iter().sum::<f32>() / 400.;
        let mut prev = x[0] - mean;
        for (i, &v) in x.iter().enumerate() {
            a[i.reverse_bits() >> (usize::BITS - 9)].0 = (v - mean - 0.97 * prev) * self.window[i];
            prev = v - mean;
        }
        for exp in 1..=9 {
            let size = 1 << exp;
            for chunk in a.chunks_exact_mut(size) {
                for j in 0..size / 2 {
                    let (s, c) = self.twiddle[j * 512 / size];
                    let (r, i) = chunk[j + size / 2];
                    let (u, v) = (r * c - i * s, r * s + i * c);
                    let (p, q) = chunk[j];
                    chunk[j] = (p + u, q + v);
                    chunk[j + size / 2] = (p - u, q - v);
                }
            }
        }
        let mut out = [0f32; 80];
        for &(k, b, w) in &self.filters {
            let (r, i) = a[k];
            out[b] += (r * r + i * i) * w;
        }
        out.map(|x| x.max(f32::EPSILON).ln())
    }
}
fn syllable(c: char) -> u32 {
    #[cfg(feature = "bundled-kws")]
    if ('一'..='鿿').contains(&c) {
        const TONES: &[u8; 41984] = include_bytes!("../assets/tones.bin");
        let offset = (c as usize - 0x4e00) * 2;
        return u16::from_le_bytes([TONES[offset], TONES[offset + 1]]) as u32;
    }
    0x110000 + c as u32
}

struct Keyword {
    name: String,
    ids: Vec<Vec<usize>>,
    paths: Vec<(f32, usize)>,
}
impl Keyword {
    fn new(spec: &str, tokens: &[&str]) -> Result<Self, String> {
        let (name, chars) = spec.split_once('=').unwrap_or((spec, spec));
        let ids: Vec<Vec<usize>> = chars
            .chars()
            .map(|c| {
                let sound = syllable(c);
                let matches: Vec<_> = tokens
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, t)| {
                        let mut letters = t.chars();
                        let first = letters.next()?;
                        (letters.next().is_none()
                            && ('一'..='鿿').contains(&first)
                            && syllable(first) == sound)
                            .then_some(idx)
                    })
                    .collect();
                if matches.is_empty() {
                    Err(format!("词表中没有「{c}」的同音同调字"))
                } else {
                    Ok(matches)
                }
            })
            .collect::<Result<_, _>>()?;
        if !(2..=12).contains(&ids.len()) {
            return Err("唤醒词需包含 2 到 12 个字".into());
        }
        Ok(Self {
            name: name.into(),
            paths: vec![(f32::NEG_INFINITY, 0); 2 * ids.len() + 1],
            ids,
        })
    }
    // Viterbi over alternating CTC blanks and labels. Restart on every frame.
    fn step(&mut self, logits: &[f32], z: f32, t: usize) -> f32 {
        self.paths[0] = (0., t);
        for j in (1..self.paths.len()).rev() {
            // Sum class probabilities in log space before updating the CTC path.
            let emission = if j % 2 == 0 {
                logits[0]
            } else {
                let group = &self.ids[j / 2];
                let mut score = logits[group[0]];
                for &id in &group[1..] {
                    let next = logits[id];
                    if next.is_finite() {
                        score = score.max(next) + (-(score - next).abs()).exp().ln_1p();
                    }
                }
                score
            };
            let mut best = self.paths[j];
            if self.paths[j - 1].0 > best.0 {
                best = self.paths[j - 1]
            }
            if j >= 3
                && j % 2 == 1
                && self.ids[j / 2] != self.ids[j / 2 - 1]
                && self.paths[j - 2].0 > best.0
            {
                best = self.paths[j - 2]
            }
            self.paths[j] = if t - best.1 > 210 {
                (f32::NEG_INFINITY, 0)
            } else {
                (best.0 + emission - z, best.1)
            };
        }
        (self.paths[self.paths.len() - 2].0 / self.ids.len() as f32).exp()
    }
}

pub struct Detector {
    shift: Vec<f32>,
    scale: Vec<f32>,
    first: Matrix,
    second: Matrix,
    blocks: Vec<Block>,
    out: Matrix,
    vocab: Matrix,
    fbank: Fbank,
    frame: [f32; 400],
    frames: VecDeque<[f32; 80]>,
    t: usize,
    keywords: Vec<Keyword>,
    threshold: f32,
}
pub fn validate(specs: &[String], labels: &str) -> Result<(), String> {
    let tokens: Vec<_> = labels.lines().collect();
    let mut seen = Vec::new();
    for spec in specs {
        let kw = Keyword::new(spec, &tokens)?;
        if seen.contains(&kw.ids) {
            return Err("存在重复发音".into());
        }
        seen.push(kw.ids);
    }
    Ok(())
}
impl Detector {
    pub fn new(
        model: &[u8],
        labels: &str,
        specs: &[String],
        threshold: f32,
    ) -> Result<Self, String> {
        if model.len() != 808716 || labels.lines().count() != 2599 {
            return Err("模型或词表尺寸不正确".into());
        }
        validate(specs, labels)?;
        let tokens: Vec<_> = labels.lines().collect();
        let keywords = specs
            .iter()
            .map(|s| Keyword::new(s, &tokens))
            .collect::<Result<_, _>>()?;
        let mut data = model;
        let shift = floats(&mut data, 400);
        let scale = floats(&mut data, 400);
        let first = Matrix::read(&mut data, 140, 400, true);
        let second = Matrix::read(&mut data, 250, 140, true);
        let blocks: Vec<_> = (0..4).map(|_| Block::read(&mut data)).collect();
        let out = Matrix::read(&mut data, 140, 250, true);
        let vocab = Matrix::read(&mut data, 2599, 140, true);

        Ok(Self {
            shift,
            scale,
            first,
            second,
            blocks,
            out,
            vocab,
            fbank: Fbank::new(),
            frame: [0.; 400],
            frames: VecDeque::new(),
            t: 0,
            keywords,
            threshold,
        })
    }
    pub fn push(&mut self, buf: &[u8]) -> Option<(String, f32)> {
        let Self {
            shift,
            scale,
            first,
            second,
            blocks,
            out,
            vocab,
            fbank,
            frame,
            frames,
            t,
            keywords,
            threshold,
        } = self;
        let n = buf.len() / 2;
        frame.copy_within(n.., 0);
        for (sample, b) in frame[400 - n..].iter_mut().zip(buf.chunks_exact(2)) {
            *sample = i16::from_le_bytes([b[0], b[1]]) as f32;
        }
        let f = fbank.extract(frame);
        if *t == 0 {
            frames.extend([f, f])
        }
        frames.push_back(f);
        *t += 1;
        if frames.len() < 5 {
            return None;
        }
        let x: Vec<_> = frames
            .iter()
            .flatten()
            .enumerate()
            .map(|(i, &v)| (v + shift[i]) * scale[i])
            .collect();
        frames.drain(..3);
        let mut h = second.apply(&first.apply(&x, false), true);
        for b in blocks {
            h = b.push(&h)?;
        }
        let logits = vocab.apply(&out.apply(&h, false), false);
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z = max + logits.iter().map(|v| (v - max).exp()).sum::<f32>().ln();

        keywords
            .iter_mut()
            .map(|k| (k.step(&logits, z, *t), &k.name))
            .filter(|(s, _)| s >= threshold)
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(s, name)| (name.clone(), s))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "bundled-kws")]
    #[test]
    fn groups_tones_before_ctc() {
        let labels = ["<blank>", "小", "晓", "笑", "白", "百"];
        let mut kw = Keyword::new("筱白", &labels).unwrap();
        assert_eq!(kw.ids, vec![vec![1, 2], vec![4]]);
        assert_eq!(kw.name, "筱白");
        kw.step(&[-30., 0., 0., -30., -30., -30.], 2f32.ln(), 0);
        assert!(kw.step(&[-30., -30., -30., -30., 0., -30.], 0., 3) > 0.99);
        assert!(validate(&["小白".into(), "晓白".into()], &labels.join("\n")).is_err());
        assert!(validate(&["小白".into(), "笑白".into()], &labels.join("\n")).is_ok());
    }
    fn detects(keyword: &str, sequence: &[usize]) -> bool {
        let mut kw = Keyword::new(keyword, &["<blank>", "小", "白", "麦"]).unwrap();
        sequence.iter().enumerate().any(|(i, &token)| {
            let mut logits = [-30.; 4];
            logits[token] = 0.;
            kw.step(&logits, 0., i * 3) > 0.24
        })
    }
    #[test]
    fn ctc_blank_and_repeats() {
        assert!(detects("小白小白", &[0, 1, 1, 0, 2, 1, 2]));
        assert!(!detects("小白小白", &[1, 2, 1, 3]));
        assert!(!detects("白白", &[2, 2]));
        assert!(detects("白白", &[2, 0, 2]));
    }
    #[test]
    fn expires_partial_match() {
        let mut seq = vec![1];
        seq.extend([0; 80]);
        seq.push(2);
        assert!(!detects("小白", &seq));
    }
}
