//! Suppress XiaoAI's own answer to a turn the bridge has taken over.
//!
//! The firmware drops playback and device instructions while it believes a
//! call is active, yet still reports recognition results. It ends that state
//! by itself, so the request is repeated until the dialog is over. Actions the
//! cloud has already carried out cannot be undone.
use std::{
    os::unix::net::UnixDatagram,
    sync::{LazyLock, Mutex},
    time::{Duration, Instant},
};
use tokio::sync::watch;

const SOCKET: &str = "/tmp/mico_aivs_lab/usock/speech.usock";
/// Longest hold, if the end of the dialog is never seen.
const LIMIT: Duration = Duration::from_secs(15);
/// Late instructions may still follow the end of the dialog.
const TRAILING: Duration = Duration::from_millis(500);

struct Hold {
    generation: u64,
    dialog: String,
    until: Instant,
}
static HOLD: LazyLock<Mutex<Hold>> = LazyLock::new(|| {
    Mutex::new(Hold {
        generation: 0,
        dialog: String::new(),
        until: Instant::now(),
    })
});
static ACTIVE: LazyLock<watch::Sender<bool>> = LazyLock::new(|| watch::channel(false).0);
static STOPPING: LazyLock<watch::Sender<u32>> = LazyLock::new(|| watch::channel(0).0);

/// The upward VoIP state message of speech.usock.
fn send(on: bool) -> bool {
    let path = std::env::var("XIAOAI_SPEECH_SOCK").unwrap_or_else(|_| SOCKET.into());
    let packet = [8, 0, 0x12, 6, 8, 5, 0x2a, 2, 8, u8::from(on)];
    UnixDatagram::unbound().is_ok_and(|s| s.send_to(&packet, path).is_ok())
}

/// Start suppressing this dialog. False when the firmware cannot be reached.
pub fn on(dialog: &str) -> bool {
    let generation = {
        let mut hold = HOLD.lock().unwrap();
        if !send(true) {
            return false;
        }
        hold.generation += 1;
        hold.dialog = dialog.into();
        hold.until = Instant::now() + LIMIT;
        ACTIVE.send_replace(true);
        hold.generation
    };
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(10)).await;
            let mut hold = HOLD.lock().unwrap();
            if hold.generation != generation {
                return;
            }
            if Instant::now() >= hold.until {
                stop(&mut hold);
                return;
            }
            send(true);
        }
    });
    true
}

fn stop(hold: &mut Hold) {
    hold.generation += 1;
    send(false);
    ACTIVE.send_replace(false);
}

/// Let native answers through again.
pub fn off() {
    let mut hold = HOLD.lock().unwrap();
    if *ACTIVE.borrow() {
        stop(&mut hold);
    }
}

/// Recover from a run that stopped while suppressing.
pub fn reset() {
    send(false);
}

/// The dialog has ended.
pub fn finished(dialog: &str) {
    let mut hold = HOLD.lock().unwrap();
    if hold.dialog == dialog {
        hold.until = hold.until.min(Instant::now() + TRAILING);
    }
}

/// Whether instructions of this dialog are being thrown away.
pub fn suppresses(dialog: &str) -> bool {
    !dialog.is_empty() && HOLD.lock().unwrap().dialog == dialog
}

/// The firmware ends the state by itself once the answer starts, and a media
/// instruction can slip through before the next request arrives. Stop the
/// player, again after the media has had time to start.
pub fn stop_media() {
    STOPPING.send_modify(|n| *n += 1);
    tokio::spawn(async {
        for delay in [0, 300, 300] {
            tokio::time::sleep(Duration::from_millis(delay)).await;
            let _ = tokio::process::Command::new("ubus")
                .args(["call", "mediaplayer", "player_play_operation"])
                .arg(r#"{"action":"stop"}"#)
                .stdout(std::process::Stdio::null())
                .status()
                .await;
        }
        STOPPING.send_modify(|n| *n -= 1);
    });
}

/// Wait before playing our own sound, which a late stop would cut off.
pub async fn released() {
    let _ = ACTIVE.subscribe().wait_for(|active| !active).await;
    let _ = STOPPING.subscribe().wait_for(|n| *n == 0).await;
}
