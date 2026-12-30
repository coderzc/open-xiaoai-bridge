#[path = "../src/fsmn.rs"]
mod fsmn;
use std::{
    io::{self, Read},
    time::Instant,
};
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(!args.is_empty());
    let mut engine = fsmn::Detector::new(
        &std::fs::read("fsmn.bin").unwrap(),
        &std::fs::read_to_string("tokens2599").unwrap(),
        &args,
        0.24,
    )
    .unwrap();
    let mut input = io::stdin().lock();
    let mut buf = [0; 800];
    let mut t = 0;
    let start = Instant::now();
    let mut last = None;
    loop {
        let len = if t == 0 { 800 } else { 320 };
        if input.read_exact(&mut buf[..len]).is_err() {
            break;
        }
        t += 1;
        if let Some((word, score)) = engine.push(&buf[..len]) {
            if last.is_none_or(|prev| t - prev > 100) {
                eprintln!("[FSMN] {word} t={}ms score={score:.3}", t * 10 + 15);
                last = Some(t)
            }
        }
    }
    eprintln!("frames={t} elapsed={:?}", start.elapsed());
}
