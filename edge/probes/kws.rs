// Standalone LX06 streaming template probe. Input: mono 16 kHz signed LE PCM.
use std::{
    io::{self, Read},
    time::Instant,
};
const N: usize = 320;
const B: usize = 18;
type Feature = [f32; B];
fn feature(bytes: &[u8]) -> (Feature, f32) {
    let mut x = [0.; N];
    let mut prev = 0.;
    let mut power = 0.;
    for (i, p) in bytes.chunks_exact(2).enumerate() {
        let v = i16::from_le_bytes([p[0], p[1]]) as f32;
        power += v * v;
        x[i] =
            (v - 0.96 * prev) * (0.54 - 0.46 * (std::f32::consts::TAU * i as f32 / N as f32).cos());
        prev = v;
    }
    let mut f = [0.; B];
    for (j, b) in f.iter_mut().enumerate() {
        for k in 0..3 {
            let hz = 750. * (9f32.powf((j as f32 + (k as f32 + 0.5) / 3.) / B as f32) - 1.) + 150.;
            let coeff = 2. * (std::f32::consts::TAU * hz / 16000.).cos();
            let (mut a, mut c) = (0., 0.);
            for &s in &x {
                (a, c) = (s + coeff * a - c, a)
            }
            *b += a * a + c * c - coeff * a * c;
        }
        *b = (*b + 1.).ln();
    }
    let mean = f.iter().sum::<f32>() / B as f32;
    for v in &mut f {
        *v -= mean
    }
    let norm = f.iter().map(|v| v * v).sum::<f32>().sqrt().max(0.1);
    for v in &mut f {
        *v /= norm
    }
    (f, (power / N as f32).sqrt())
}
struct Template {
    frames: Vec<Feature>,
    cost: Vec<f32>,
}
impl Template {
    fn new(pcm: &[u8]) -> Self {
        let data: Vec<_> = pcm.chunks_exact(N * 2).map(feature).collect();
        let floor = data.iter().map(|x| x.1).fold(0., f32::max) * 0.035;
        let start = data
            .iter()
            .position(|x| x.1 > floor)
            .expect("silent template");
        let end = data.iter().rposition(|x| x.1 > floor).unwrap();
        let frames: Vec<_> = data[start..=end].iter().map(|x| x.0).collect();
        let mut cost = vec![f32::INFINITY; frames.len() + 1];
        cost[0] = 0.;
        Self { frames, cost }
    }
    fn push(&mut self, x: &Feature) -> f32 {
        let mut diag = 0f32;
        for (i, t) in self.frames.iter().enumerate() {
            let d = 1. - t.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
            let old = self.cost[i + 1];
            self.cost[i + 1] = d + diag.min(old.min(self.cost[i]) + 0.16);
            diag = old;
        }
        self.cost[self.frames.len()] / self.frames.len() as f32
    }
}
fn main() {
    let mut templates: Vec<_> = std::env::args()
        .skip(1)
        .map(|p| Template::new(&std::fs::read(p).unwrap()))
        .collect();
    assert!(!templates.is_empty());
    let mut input = io::stdin().lock();
    let mut buf = [0u8; N * 2];
    let mut count = 0;
    let start = Instant::now();
    let mut best = 2f32;
    let mut peak = 0f32;
    let mut last = None;
    while input.read_exact(&mut buf).is_ok() {
        count += 1;
        let (x, rms) = feature(&buf);
        peak = peak.max(rms);
        let score = templates.iter_mut().map(|t| t.push(&x)).fold(2., f32::min);
        best = best.min(score);
        if score < 0.29 && last.is_none_or(|i| count - i > 70) {
            eprintln!("[KWS] match t={}ms cost={score:.3}", count * 20);
            last = Some(count)
        }
        if count % 100 == 0 {
            eprintln!("[KWS] t={}s min={best:.3} peak_rms={peak:.0}", count / 50);
            best = 2.;
            peak = 0.;
        }
    }
    eprintln!(
        "[KWS] frames={count} wall={:?} last_min={best:.3}",
        start.elapsed()
    );
}
