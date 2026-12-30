// Probe: hold the firmware VoIP filter on from the final ASR result until the dialog ends.
use std::{fs, io::{Read, Seek, SeekFrom}, os::unix::net::UnixDatagram, thread::sleep, time::{Duration, Instant}};
const LOG: &str = "/tmp/mico_aivs_lab/instruction.log";
const SOCK: &str = "/tmp/mico_aivs_lab/usock/speech.usock";
fn up() -> f64 { fs::read_to_string("/proc/uptime").unwrap().split(' ').next().unwrap().parse().unwrap() }
fn field(l: &str, k: &str) -> String { l.split(&format!("\"{k}\":\"")).nth(1).and_then(|v| v.split('"').next()).unwrap_or("").into() }
fn main() {
    let on = std::env::args().nth(1).as_deref() == Some("on");
    let s = UnixDatagram::unbound().unwrap();
    let send = |v: u8| { if let Err(e) = s.send_to(&[8, 0, 0x12, 6, 8, 5, 0x2a, 2, 8, v], SOCK) { println!("send failed {e}") } };
    let mut f = fs::File::open(LOG).unwrap();
    let mut pos = f.seek(SeekFrom::End(0)).unwrap();
    let (mut pending, mut buf) = (String::new(), Vec::new());
    let (start, mut hit, mut finish, mut sent) = (Instant::now(), None::<Instant>, None::<Instant>, Instant::now());
    loop {
        if fs::metadata(LOG).map_or(false, |m| m.len() < pos) { f = fs::File::open(LOG).unwrap(); pos = 0; }
        buf.clear();
        pos += f.read_to_end(&mut buf).unwrap_or(0) as u64;
        pending.push_str(&String::from_utf8_lossy(&buf));
        while let Some(i) = pending.find('\n') {
            let line: String = pending.drain(..=i).collect();
            let (ns, name) = (field(&line, "namespace"), field(&line, "name"));
            if hit.is_none() {
                if name == "RecognizeResult" && line.contains("\"is_final\":true") && !field(&line, "text").is_empty() {
                    if on { send(1); sent = Instant::now(); }
                    hit = Some(Instant::now());
                    println!("final_at {:.2} text {}", up(), field(&line, "text"));
                }
            } else if name != "RecognizeResult" {
                println!("+{}ms {ns}.{name}", hit.unwrap().elapsed().as_millis());
                if ns == "Dialog" && name == "Finish" { finish = Some(Instant::now()); }
            }
        }
        if let Some(h) = hit {
            if h.elapsed() > Duration::from_secs(6) || finish.map_or(false, |t| t.elapsed() > Duration::from_millis(900)) { break; }
            if on && sent.elapsed() >= Duration::from_millis(10) { send(1); sent = Instant::now(); }
        }
        if start.elapsed() > Duration::from_secs(12) { println!("no final result"); break; }
        sleep(Duration::from_millis(2));
    }
    if on { send(0); println!("filter off"); }
}
