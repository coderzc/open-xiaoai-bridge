//! Echo canceller and barge-in state machine for the LX06 microphone stream.
//!
//! Capture is 48 kHz, 8 channels, S32_LE. Channels 0-5 are microphones and
//! channel 6 is the digital playback loopback. Output is 8-channel S16_LE, the
//! format the stock speech process reads. Outside of an armed reply the audio
//! is passed through untouched, so native wake-up behaves as before.
use std::{collections::VecDeque, f64::consts::PI};

pub const HOP: usize = 256; // 16 ms at 16 kHz
pub const MICS: usize = 6;
pub const FRAMES: usize = HOP * 3;
pub const INPUT: usize = FRAMES * 32;
pub const OUTPUT: usize = FRAMES * 16;
const N: usize = 1024;
const BINS: usize = N / 2 + 1;
const TAPS: usize = 8;
const REF: usize = MICS;
const FIR: usize = 48;
const PHASE: usize = FIR / 3;
// Microphones are scaled up so residual levels stay well above rounding noise.
const MIC_GAIN: f32 = 8.0;

type Hop = [f32; HOP];
#[derive(Clone, Copy, Default)]
struct C(f32, f32);
#[derive(Clone, Copy, Default)]
struct D(f64, f64);
impl D {
    fn sub_mul(&mut self, a: D, b: D) {
        self.0 -= a.0 * b.0 - a.1 * b.1;
        self.1 -= a.0 * b.1 + a.1 * b.0;
    }
    fn conj(self) -> D {
        D(self.0, -self.1)
    }
    fn div(self, v: f64) -> D {
        D(self.0 / v, self.1 / v)
    }
}

struct Fft {
    twiddle: Vec<C>,
    order: Vec<usize>,
}
impl Fft {
    fn new() -> Self {
        let bits = N.trailing_zeros();
        Self {
            twiddle: (0..N / 2)
                .map(|i| {
                    let a = -2.0 * PI * i as f64 / N as f64;
                    C(a.cos() as f32, a.sin() as f32)
                })
                .collect(),
            order: (0..N)
                .map(|i| i.reverse_bits() >> (usize::BITS - bits))
                .collect(),
        }
    }
    fn run(&self, x: &mut [C], inverse: bool) {
        for (i, &j) in self.order.iter().enumerate() {
            if i < j {
                x.swap(i, j)
            }
        }
        let mut len = 2;
        while len <= N {
            let (half, stride) = (len / 2, N / len);
            for block in x.chunks_exact_mut(len) {
                let (lo, hi) = block.split_at_mut(half);
                for (k, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                    let mut w = self.twiddle[k * stride];
                    if inverse {
                        w.1 = -w.1
                    }
                    let t = C(b.0 * w.0 - b.1 * w.1, b.0 * w.1 + b.1 * w.0);
                    *b = C(a.0 - t.0, a.1 - t.1);
                    *a = C(a.0 + t.0, a.1 + t.1);
                }
            }
            len *= 2;
        }
    }
}

/// Linear subband canceller. Per bin, the echo is the last `TAPS` loopback
/// frames times a transfer function solved from averaged cross-spectra.
struct Canceller {
    fft: Fft,
    window: Vec<f32>,
    input: Vec<[f32; N]>,
    overlap: Vec<[f32; N]>,
    history: Vec<[C; TAPS]>,
    auto: Vec<[[D; TAPS]; TAPS]>,
    cross: Vec<[[D; MICS]; TAPS]>,
    filter: Vec<[[C; TAPS]; MICS]>,
    spectra: Vec<[C; BINS]>,
    hops: usize,
}
impl Canceller {
    fn new() -> Self {
        Self {
            fft: Fft::new(),
            window: (0..N)
                .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / N as f64).cos()).sqrt() as f32)
                .collect(),
            input: vec![[0.; N]; MICS + 1],
            overlap: vec![[0.; N]; MICS],
            history: vec![Default::default(); BINS],
            auto: vec![Default::default(); BINS],
            cross: vec![Default::default(); BINS],
            filter: vec![Default::default(); BINS],
            spectra: vec![[C::default(); BINS]; MICS + 1],
            hops: 0,
        }
    }
    /// Forget buffered audio but keep the learned filter.
    fn restart(&mut self) {
        self.input.fill([0.; N]);
        self.overlap.fill([0.; N]);
        self.history.fill(Default::default());
    }
    fn solve(&mut self, k: usize) {
        let r = &self.auto[k];
        let mean = (0..TAPS).map(|i| r[i][i].0).sum::<f64>() / TAPS as f64;
        let reg = mean * 1e-3 + 1.;
        let mut g = [[D::default(); TAPS]; TAPS];
        for i in 0..TAPS {
            for j in 0..=i {
                let mut s = r[i][j];
                if i == j {
                    s.0 += reg
                }
                for q in 0..j {
                    s.sub_mul(g[i][q], g[j][q].conj())
                }
                g[i][j] = if i == j {
                    D(s.0.max(1e-9).sqrt(), 0.)
                } else {
                    s.div(g[j][j].0)
                };
            }
        }
        for m in 0..MICS {
            let mut v = [D::default(); TAPS];
            for i in 0..TAPS {
                let mut s = self.cross[k][i][m];
                for q in 0..i {
                    s.sub_mul(g[i][q], v[q])
                }
                v[i] = s.div(g[i][i].0);
            }
            for i in (0..TAPS).rev() {
                let mut s = v[i];
                for q in i + 1..TAPS {
                    s.sub_mul(g[q][i].conj(), v[q])
                }
                v[i] = s.div(g[i][i].0);
            }
            for (h, v) in self.filter[k][m].iter_mut().zip(v) {
                *h = C(v.0 as f32, v.1 as f32)
            }
        }
    }
    fn process(&mut self, x: &[Hop], out: &mut [Hop]) {
        for (buf, x) in self.input.iter_mut().zip(x) {
            buf.copy_within(HOP.., 0);
            buf[N - HOP..].copy_from_slice(x);
        }
        // Two real channels per complex transform. The loopback is alone.
        let mut z = vec![C::default(); N];
        for a in (0..=MICS).step_by(2) {
            for i in 0..N {
                let second = self.input.get(a + 1).map_or(0., |b| b[i]);
                z[i] = C(self.input[a][i] * self.window[i], second * self.window[i]);
            }
            self.fft.run(&mut z, false);
            for k in 0..BINS {
                let (u, v) = (z[k], z[(N - k) % N]);
                self.spectra[a][k] = C((u.0 + v.0) * 0.5, (u.1 - v.1) * 0.5);
                if a < MICS {
                    self.spectra[a + 1][k] = C((u.1 + v.1) * 0.5, (v.0 - u.0) * 0.5);
                }
            }
        }
        let active = self.input[REF].iter().map(|v| v * v).sum::<f32>() / N as f32 > 4.;
        self.hops += 1;
        let keep = (-(HOP as f64) / 16000. / 6.).exp();
        for k in 0..BINS {
            self.history[k].copy_within(..TAPS - 1, 1);
            self.history[k][0] = self.spectra[REF][k];
            let xh = self.history[k];
            if active {
                for i in 0..TAPS {
                    for j in 0..=i {
                        let r = &mut self.auto[k][i][j];
                        let (a, b) = (xh[i], xh[j]);
                        r.0 = r.0 * keep + (a.0 * b.0 + a.1 * b.1) as f64;
                        r.1 = r.1 * keep + (a.0 * b.1 - a.1 * b.0) as f64;
                    }
                    for m in 0..MICS {
                        let p = &mut self.cross[k][i][m];
                        let (a, y) = (xh[i], self.spectra[m][k]);
                        p.0 = p.0 * keep + (a.0 * y.0 + a.1 * y.1) as f64;
                        p.1 = p.1 * keep + (a.0 * y.1 - a.1 * y.0) as f64;
                    }
                }
                if self.hops % 4 == 0 {
                    self.solve(k)
                }
            }
            for m in 0..MICS {
                let y = self.spectra[m][k];
                let mut e = y;
                for (h, x) in self.filter[k][m].iter().zip(&xh) {
                    e.0 -= h.0 * x.0 - h.1 * x.1;
                    e.1 -= h.0 * x.1 + h.1 * x.0;
                }
                // An unconverged filter must never add energy.
                if e.0 * e.0 + e.1 * e.1 <= y.0 * y.0 + y.1 * y.1 {
                    self.spectra[m][k] = e
                }
            }
        }
        for a in (0..MICS).step_by(2) {
            for k in 0..BINS {
                let (u, v) = (self.spectra[a][k], self.spectra[a + 1][k]);
                z[k] = C(u.0 - v.1, u.1 + v.0);
                if k > 0 && k < N / 2 {
                    z[N - k] = C(u.0 + v.1, v.0 - u.1)
                }
            }
            self.fft.run(&mut z, true);
            for c in [a, a + 1] {
                let sum = &mut self.overlap[c];
                for i in 0..N {
                    let v = if c == a { z[i].0 } else { z[i].1 };
                    sum[i] += v * self.window[i] / (2.0 * N as f32);
                }
                out[c].copy_from_slice(&sum[..HOP]);
                sum.copy_within(HOP.., 0);
                sum[N - HOP..].fill(0.);
            }
        }
    }
    fn export(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        for k in 0..BINS {
            let mean = (0..TAPS).map(|i| self.auto[k][i][i].0).sum::<f64>() / TAPS as f64;
            out.extend((mean as f32).to_le_bytes());
            for v in self.filter[k].iter().flatten() {
                out.extend(v.0.to_le_bytes());
                out.extend(v.1.to_le_bytes());
            }
        }
        out
    }
    /// Seed the averages with a saved filter, as a prior that fades while learning.
    fn import(&mut self, data: &[u8]) -> bool {
        let Some(data) = data.strip_prefix(MAGIC) else {
            return false;
        };
        let values: Vec<f32> = data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let stride = 1 + MICS * TAPS * 2;
        if data.len() != BINS * stride * 4 || !values.iter().all(|v| v.is_finite()) {
            return false;
        }
        for (k, bin) in values.chunks_exact(stride).enumerate() {
            let weight = bin[0].max(0.) as f64 * 0.3;
            for i in 0..TAPS {
                self.auto[k][i][i] = D(weight, 0.);
                for m in 0..MICS {
                    let at = 1 + (m * TAPS + i) * 2;
                    self.filter[k][m][i] = C(bin[at], bin[at + 1]);
                    self.cross[k][i][m] = D(bin[at] as f64 * weight, bin[at + 1] as f64 * weight);
                }
            }
        }
        true
    }
}
const MAGIC: &[u8] = b"XAEC1\0\0\0";

/// 48 kHz to 16 kHz and back with one shared low-pass filter.
struct Resampler {
    taps: [f32; FIR],
    down: Vec<[f32; FIR + FRAMES]>,
    up: Vec<[f32; PHASE + HOP]>,
}
impl Resampler {
    fn new() -> Self {
        let mut taps = [0f32; FIR];
        for (i, v) in taps.iter_mut().enumerate() {
            let t = i as f64 - (FIR as f64 - 1.) / 2.;
            let window = 0.54 - 0.46 * (2. * PI * i as f64 / (FIR as f64 - 1.)).cos();
            *v = ((2. * PI * 7300. / 48000. * t).sin() / (PI * t) * window) as f32;
        }
        let sum: f32 = taps.iter().sum();
        taps.iter_mut().for_each(|v| *v /= sum);
        Self {
            taps,
            down: vec![[0.; FIR + FRAMES]; MICS + 1],
            up: vec![[0.; PHASE + HOP]; MICS],
        }
    }
    fn down(&mut self, raw: &[u8], out: &mut [Hop]) {
        for (c, (line, out)) in self.down.iter_mut().zip(out).enumerate() {
            line.copy_within(FRAMES.., 0);
            let gain = if c == REF { 1. } else { MIC_GAIN } / 65536.;
            for (v, frame) in line[FIR..].iter_mut().zip(raw.chunks_exact(32)) {
                *v = i32::from_le_bytes(frame[c * 4..c * 4 + 4].try_into().unwrap()) as f32 * gain
            }
            for (i, v) in out.iter_mut().enumerate() {
                let part = &line[(i + 1) * 3..(i + 1) * 3 + FIR];
                *v = part.iter().zip(&self.taps).map(|(a, b)| a * b).sum();
            }
        }
    }
    fn up(&mut self, clean: &[Hop]) -> Vec<u8> {
        let mut out = vec![0; OUTPUT];
        for (c, (line, clean)) in self.up.iter_mut().zip(clean).enumerate() {
            line.copy_within(HOP.., 0);
            line[PHASE..].copy_from_slice(clean);
            for i in 0..HOP {
                for phase in 0..3 {
                    let v: f32 = (0..PHASE)
                        .map(|j| line[PHASE + i - j] * self.taps[j * 3 + phase])
                        .sum();
                    let v = (v * 3. / MIC_GAIN).round().clamp(-32768., 32767.) as i16;
                    let at = ((i * 3 + phase) * 8 + c) * 2;
                    out[at..at + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        out
    }
}

fn level<'a>(v: impl Iterator<Item = &'a f32>) -> f32 {
    let (sum, n) = v.fold((0., 0), |(s, n), v| (s + v * v, n + 1));
    10. * (sum / n as f32 + 1e-3).log10() - 90.3
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    /// Untouched audio for native wake-up.
    Pass,
    /// A reply is being prepared or played. Listen for a talker over it.
    Armed,
    /// Talker found. Silence until the native recognizer is listening.
    Hold(u32),
    /// Play the buffered speech from just before its onset: quiet and total hops.
    Replay(u32, u32),
}
const FLOOR: f32 = -46.;
const BELOW_MIC: f32 = 18.;
// Coughs and knocks are short, so a talker has to last: 12 of 16 hops.
const VOTES: u32 = 16;
const NEEDED: u32 = 12;
const LEAD: usize = 19; // About 300 ms before the first voiced hop.
const HOLD: u32 = 190;
const QUIET: u32 = 75;
const LONGEST: u32 = 1875;
const RING: usize = 300;

pub struct Engine {
    canceller: Canceller,
    resampler: Resampler,
    mode: Mode,
    ring: VecDeque<(Vec<u8>, bool)>,
    mics: VecDeque<f32>,
    votes: u32,
    playing: u32,
    learned: u32,
    reduction: f32,
    trained: bool,
    /// A saved filter was loaded and only needs to prove itself.
    warm: bool,
}
impl Engine {
    pub fn new(saved: Option<&[u8]>) -> Self {
        let mut canceller = Canceller::new();
        let warm = saved.is_some_and(|v| canceller.import(v));
        Self {
            canceller,
            resampler: Resampler::new(),
            mode: Mode::Pass,
            ring: VecDeque::new(),
            mics: VecDeque::new(),
            votes: 0,
            playing: 0,
            learned: 0,
            reduction: 0.,
            trained: false,
            warm,
        }
    }
    pub fn arm(&mut self) {
        self.canceller.restart();
        self.resampler = Resampler::new();
        self.ring.clear();
        self.mics.clear();
        self.votes = 0;
        self.playing = 0;
        self.mode = Mode::Armed;
    }
    pub fn disarm(&mut self) {
        self.mode = Mode::Pass;
        self.ring.clear();
    }
    pub fn release(&mut self) {
        if matches!(self.mode, Mode::Hold(_)) {
            self.mode = Mode::Replay(0, 0)
        }
    }
    pub fn reduction(&self) -> f32 {
        self.reduction
    }
    pub fn trained(&self) -> bool {
        self.trained
    }
    /// A filter worth saving, once enough playback has been observed.
    pub fn snapshot(&self) -> Option<Vec<u8>> {
        (self.trained && self.learned > 600 && self.reduction > 18.)
            .then(|| self.canceller.export())
    }
    /// Process one 16 ms block. Returns the audio and whether a talker was found.
    pub fn step(&mut self, raw: &[u8]) -> (Vec<u8>, bool) {
        if self.mode == Mode::Pass {
            return (pass(raw), false);
        }
        let mut x = [[0.; HOP]; MICS + 1];
        let mut y = [[0.; HOP]; MICS];
        self.resampler.down(raw, &mut x);
        self.canceller.process(&x, &mut y);
        let clean = level(y.iter().flatten());
        // The canceller delays its output by three hops.
        self.mics.push_front(level(x[..MICS].iter().flatten()));
        self.mics.truncate(6);
        let mic = self.mics.iter().copied().fold(-99., f32::max);
        if level(x[REF].iter()) > -65. {
            self.playing = 30;
            self.learned = self.learned.saturating_add(1);
            if mic > -45. {
                self.reduction += 0.02 * (mic - clean - self.reduction)
            }
        } else {
            self.playing = self.playing.saturating_sub(1)
        }
        // Never trust a saved filter blindly: the room or volume may differ.
        if self.learned > if self.warm { 60 } else { 190 } {
            self.trained = self.reduction > if self.trained { 8. } else { 14. }
        }
        // Until the filter has converged, its own residual must not count.
        let voiced = clean > FLOOR.max(mic - BELOW_MIC.min(self.reduction - 8.));
        self.ring
            .push_back((self.resampler.up(&y), clean > FLOOR - 4.));
        if self.ring.len() > RING {
            self.ring.pop_front();
        }
        let silence = || vec![0; OUTPUT];
        match self.mode {
            Mode::Pass => unreachable!(),
            Mode::Armed => {
                while self.ring.len() > VOTES as usize + LEAD {
                    self.ring.pop_front();
                }
                self.votes = (self.votes << 1 | u32::from(voiced)) & ((1 << VOTES) - 1);
                if self.playing == 0 || !self.trained {
                    return (pass(raw), false);
                }
                if self.votes.count_ones() >= NEEDED {
                    self.mode = Mode::Hold(0);
                    return (silence(), true);
                }
                (silence(), false)
            }
            Mode::Hold(n) => {
                self.mode = Mode::Hold(n + 1);
                if n >= HOLD {
                    self.disarm()
                }
                (silence(), false)
            }
            Mode::Replay(quiet, total) => {
                let (audio, loud) = self.ring.pop_front().unwrap();
                let quiet = if loud { 0 } else { quiet + 1 };
                self.mode = Mode::Replay(quiet, total + 1);
                if quiet >= QUIET || total >= LONGEST {
                    self.disarm()
                }
                (audio, false)
            }
        }
    }
}
/// The same truncation ALSA applies when the stock process reads S16.
fn pass(raw: &[u8]) -> Vec<u8> {
    raw.chunks_exact(4).flat_map(|v| [v[2], v[3]]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Room {
        seed: u32,
        env: f32,
        played: Vec<f32>,
        t: usize,
    }
    impl Room {
        fn new() -> Self {
            Self {
                seed: 7,
                env: 0.,
                played: vec![0.; 4000],
                t: 0,
            }
        }
        fn noise(&mut self) -> f32 {
            self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (self.seed >> 8) as f32 / 8388608. - 1.
        }
        /// Speech-like playback, three reflections and an optional talker.
        fn block(&mut self, play: bool, talk: bool) -> Vec<u8> {
            let mut raw = vec![0u8; INPUT];
            for frame in raw.chunks_exact_mut(32) {
                self.t += 1;
                self.env = if self.t / 6000 % 3 == 0 { 0.1 } else { 1. };
                let v = if play {
                    self.noise() * 0.05 * self.env
                } else {
                    0.
                };
                self.played.push(v);
                let n = self.played.len();
                let at = |d: usize| self.played[n - d];
                let echo = at(90) * 0.1 + at(700) * 0.04 - at(2500) * 0.02;
                let voice = if talk {
                    (self.t as f32 * 0.041).sin() * 0.004 + (self.t as f32 * 0.13).sin() * 0.003
                } else {
                    0.
                };
                for c in 0..8 {
                    let v = if c < MICS {
                        echo * (1. - c as f32 * 0.05) + voice + self.noise() * 0.0001
                    } else {
                        v
                    };
                    let v = (v * 2147483648.) as i32;
                    frame[c * 4..c * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            raw
        }
    }
    fn mic(out: &[u8]) -> f32 {
        let v: Vec<f32> = out
            .chunks_exact(16)
            .map(|f| i16::from_le_bytes([f[0], f[1]]) as f32)
            .collect();
        level(v.iter())
    }
    fn trained() -> (Engine, Room) {
        let (mut e, mut room) = (Engine::new(None), Room::new());
        e.arm();
        for _ in 0..400 {
            assert!(!e.step(&room.block(true, false)).1, "echo is not a talker");
        }
        assert!(e.trained(), "{}", e.reduction());
        (e, room)
    }
    #[test]
    fn passes_audio_untouched_until_armed() {
        let (mut e, mut room) = (Engine::new(None), Room::new());
        let raw = room.block(true, true);
        let (out, heard) = e.step(&raw);
        assert!(!heard && out.len() == OUTPUT);
        assert_eq!(&out[..2], &raw[2..4]);
        assert_eq!(&out[12..14], &raw[26..28], "loopback is kept");
    }
    #[test]
    fn replays_the_talker_from_before_the_onset() {
        let (mut e, mut room) = trained();
        for _ in 0..200 {
            let (out, heard) = e.step(&room.block(true, false));
            assert!(!heard && out.iter().all(|v| *v == 0));
        }
        let onset = (0..40)
            .find(|_| e.step(&room.block(true, true)).1)
            .expect("talker over playback");
        assert!(onset < 20, "{onset}");
        for _ in 0..20 {
            assert!(e.step(&room.block(false, true)).0.iter().all(|v| *v == 0));
        }
        e.release();
        let replay: Vec<f32> = (0..60)
            .map(|_| mic(&e.step(&room.block(false, true)).0))
            .collect();
        let start = replay.iter().position(|v| *v > -55.).unwrap();
        assert!((8..=28).contains(&start), "{start} {replay:?}");
        assert!(replay[start + 2..].iter().all(|v| *v > -55.), "no gap");
        // Buffered speech finishes, then native audio returns by itself.
        for _ in 0..200 {
            e.step(&room.block(false, false));
        }
        assert_eq!(e.mode, Mode::Pass);
    }
    #[test]
    fn saved_filter_only_shortens_learning() {
        let (mut e, mut room) = trained();
        for _ in 0..400 {
            e.step(&room.block(true, false));
        }
        let saved = e.snapshot().unwrap();
        let mut e = Engine::new(Some(&saved));
        e.arm();
        assert!(!e.trained(), "not trusted before it is measured");
        for i in 0..300 {
            assert!(!e.step(&room.block(true, false)).1);
            assert!(i != 120 || e.trained(), "{}", e.reduction());
        }
        assert!(e.reduction() > 14., "{}", e.reduction());
        assert!(!Engine::new(Some(&saved[..90])).trained());
    }
    /// Replay a device capture: AEC_CAPTURE=file cargo test --release capture -- --nocapture
    #[test]
    fn replays_a_device_capture() {
        let Ok(path) = std::env::var("AEC_CAPTURE") else {
            return;
        };
        let saved = std::env::var("AEC_FILTER")
            .ok()
            .map(|p| std::fs::read(p).unwrap());
        let mut e = Engine::new(saved.as_deref());
        let from: f32 = std::env::var("AEC_FROM").map_or(0., |v| v.parse().unwrap());
        e.arm();
        for (i, raw) in std::fs::read(path).unwrap().chunks_exact(INPUT).enumerate() {
            if (i as f32) * 0.016 < from {
                continue;
            }
            let heard = e.step(raw).1;
            if heard || i % 60 == 0 {
                println!(
                    "{:.2}s heard {heard} trained {} reduction {:.1} {:?}",
                    i as f32 * 0.016,
                    e.trained(),
                    e.reduction(),
                    e.mode
                );
            }
            if e.mode == Mode::Hold(9) {
                e.arm()
            }
        }
    }
    #[test]
    fn hold_expires_without_a_listener() {
        let (mut e, mut room) = trained();
        while !e.step(&room.block(true, true)).1 {}
        for _ in 0..=HOLD {
            e.step(&room.block(false, false));
        }
        assert_eq!(e.mode, Mode::Pass);
        e.release();
        assert_eq!(e.mode, Mode::Pass);
    }
}
