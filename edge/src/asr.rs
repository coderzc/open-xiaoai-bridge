//! Keep XiaoAI's recognizer but switch off its own answer for one turn.
//!
//! The firmware can ask the cloud for text only, and clears the switch itself
//! after a completed turn. Nothing sets it, so it is written into the running
//! process. The address is only valid for the exact binary below.
use ring::digest::{digest, SHA256};
use std::{
    fs::{File, OpenOptions},
    os::unix::fs::FileExt,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

/// Switched off in favour of the instruction filter in `mute`, which also
/// covers turns started by the native wake word. Unlike this switch, the
/// filter cannot stop actions the cloud performs itself.
const ENABLED: bool = false;
/// mico_aivs_lab of LX06 firmware 1.88.206.
const FIRMWARE: &str = "59dcc1c698b6c2aaa1c6ef6be2412ec93f3c10f247649bf9ca09c795afc0ce8c";
const FLAGS: u64 = 0x89c80;
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Memory of the running client, when it is the supported binary.
fn memory() -> Option<File> {
    let pid = std::fs::read_dir("/proc")
        .ok()?
        .flatten()
        .filter_map(|e| e.file_name().to_string_lossy().parse::<u32>().ok())
        .find(|pid| {
            std::fs::read_to_string(format!("/proc/{pid}/comm"))
                .is_ok_and(|name| name.trim() == "mico_aivs_lab")
        })?;
    let binary = std::fs::read(format!("/proc/{pid}/exe")).ok()?;
    let hash: String = digest(&SHA256, &binary)
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if hash != FIRMWARE {
        return None;
    }
    OpenOptions::new()
        .read(true)
        .write(true)
        .open(format!("/proc/{pid}/mem"))
        .ok()
}

/// Write both switches, unless the memory does not look like two switches.
fn write(memory: &File, on: bool) -> bool {
    let mut current = [0; 2];
    memory.read_exact_at(&mut current, FLAGS).is_ok()
        && current.iter().all(|b| *b <= 1)
        && memory.write_all_at(&[u8::from(on); 2], FLAGS).is_ok()
}

/// Restore native answers.
pub fn disarm() {
    GENERATION.fetch_add(1, Ordering::SeqCst);
    if let Some(memory) = memory() {
        write(&memory, false);
    }
}

/// Call right before waking the recognizer. The next turn returns text only.
pub fn arm() {
    if !ENABLED {
        return;
    }
    let generation = GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
    if !memory().is_some_and(|m| write(&m, true)) {
        super::status::record("固件不支持屏蔽小爱回答");
        return;
    }
    // A cancelled turn never clears the switch, and a later native turn would
    // stay silent. The request has been sent well within this delay.
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(2)).await;
        if GENERATION.load(Ordering::SeqCst) == generation {
            disarm();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn writes_only_over_switches() {
        let path = std::env::temp_dir().join(format!("asr-{}", std::process::id()));
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        file.write_all_at(&[0, 0, 9], FLAGS).unwrap();
        let read = || {
            let mut v = [0; 3];
            file.read_exact_at(&mut v, FLAGS).unwrap();
            v
        };
        assert!(write(&file, true));
        assert_eq!(read(), [1, 1, 9]);
        assert!(write(&file, false));
        assert_eq!(read(), [0, 0, 9]);
        file.write_all_at(&[7, 0], FLAGS).unwrap();
        assert!(!write(&file, true));
        assert_eq!(read(), [7, 0, 9]);
        std::fs::remove_file(path).unwrap();
    }
}
