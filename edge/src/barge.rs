//! Interrupt a spoken reply by talking over it, without a wake word.
//!
//! A worker process feeds the stock speech process through a FIFO. Only that
//! process sees it, through a private ALSA configuration, and system files
//! stay unchanged. A detached guard restores native capture if this program dies.
use super::{aec, status, Shared};
use std::{
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::Path,
    process::Stdio,
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, Command},
    sync::{mpsc, watch},
    time::{sleep, timeout},
};

const DIR: &str = "/tmp/xiaoai-aec";
const FILTER: &str = "aec-filter.bin";
const SPEECH: &str = "/usr/bin/mipns-xiaomi";
const SERVICE: &str = "/etc/init.d/pns";
const ALSA: &str = "/usr/share/alsa/alsa.conf";
const ASOUND: &str = "/etc/asound.conf";
#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0x800;
#[cfg(not(target_os = "linux"))]
const O_NONBLOCK: i32 = 0x4;
const GUARD: &str = r#"#!/bin/sh
# Restore the stock speech process when the bridge exits unexpectedly.
trap '' HUP
cd /tmp/xiaoai-aec || exit
while [ -d "/proc/$1" ]; do sleep 1; done
killall mipns-xiaomi
i=0
while pidof mipns-xiaomi >/dev/null && [ $i -lt 10 ]; do
    i=$((i + 1))
    [ $i = 6 ] && killall -9 mipns-xiaomi
    sleep 1
done
[ -s worker.pid ] && kill "$(cat worker.pid)"
/etc/init.d/pns start
cd / && rm -rf /tmp/xiaoai-aec
"#;

type Result<T> = std::result::Result<T, &'static str>;

struct Link {
    commands: mpsc::UnboundedSender<u8>,
    ready: bool,
}
static LINK: Mutex<Option<Link>> = Mutex::new(None);
static STATUS: Mutex<&str> = Mutex::new("已关闭");
static REDUCTION: AtomicU64 = AtomicU64::new(0);
static COUNT: AtomicU64 = AtomicU64::new(0);
static HEARD: std::sync::LazyLock<watch::Sender<u64>> =
    std::sync::LazyLock::new(|| watch::channel(0).0);

fn set(message: &'static str) {
    *STATUS.lock().unwrap() = message
}
pub fn info() -> serde_json::Value {
    serde_json::json!({"status":*STATUS.lock().unwrap(),"count":COUNT.load(Ordering::Relaxed),
        "reduction_db":REDUCTION.load(Ordering::Relaxed)})
}

/// Listening for a talker while one reply is prepared and played.
pub struct Armed {
    commands: mpsc::UnboundedSender<u8>,
    heard: watch::Receiver<u64>,
    released: bool,
}
pub fn arm() -> Option<Armed> {
    let link = LINK.lock().unwrap();
    let link = link.as_ref().filter(|l| l.ready)?;
    let heard = HEARD.subscribe();
    link.commands.send(b'A').ok()?;
    Some(Armed {
        commands: link.commands.clone(),
        heard,
        released: false,
    })
}
/// Resolves when a talker is found. Never resolves while not armed.
pub async fn heard(armed: &mut Option<Armed>) {
    if let Some(armed) = armed {
        if armed.heard.changed().await.is_ok() {
            COUNT.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    std::future::pending().await
}
impl Armed {
    /// The native recognizer is listening. Hand over the buffered speech.
    pub fn release(mut self) {
        self.released = self.commands.send(b'G').is_ok();
    }
}
impl Drop for Armed {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.commands.send(b'D');
        }
    }
}

/// End audio processes left behind by an earlier run. They keep the capture
/// device busy. Call only before this run starts its own.
pub fn remove_orphans() {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Ok(line) = std::fs::read(entry.path().join("cmdline")) else {
            continue;
        };
        let line = String::from_utf8_lossy(&line);
        if pid != std::process::id()
            && line.contains("xiaoai-bridge-edge\0")
            && line.contains("--aec-worker\0")
        {
            let _ = std::process::Command::new("kill")
                .arg(pid.to_string())
                .status();
        }
    }
}
/// Entry point of the audio process: `--aec-worker FIFO FILTER`.
pub fn worker(fifo: &str, filter: &str) -> std::io::Result<()> {
    let saved = std::fs::read(filter).ok();
    let mut engine = aec::Engine::new(saved.as_deref());
    let mut store = true;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        // Keep feeding audio after end of input. The guard ends this process
        // once the speech process no longer depends on it.
        for b in std::io::stdin().bytes().map_while(|b| b.ok()) {
            if tx.send(b).is_err() {
                break;
            }
        }
    });
    let mut child = std::process::Command::new("arecord")
        .args(["-q", "-t", "raw", "-D", "Capture", "-f", "S32_LE"])
        .args(["-r", "48000", "-c", "8"])
        .args(["--buffer-size", "6144", "--period-size", "768"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .stdin(Stdio::null())
        .spawn()?;
    let mut input = child.stdout.take().unwrap();
    let mut output = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(O_NONBLOCK)
        .open(fifo)?;
    let say = |line: std::fmt::Arguments| {
        let mut out = std::io::stdout();
        let _ = writeln!(out, "{line}").and_then(|_| out.flush());
    };
    let mut raw = vec![0; aec::INPUT];
    let mut queue = std::collections::VecDeque::new();
    let mut blocks = 0u32;
    let result = loop {
        if let Err(e) = input.read_exact(&mut raw) {
            break Err(e);
        }
        for command in rx.try_iter() {
            match command {
                b'A' => engine.arm(),
                b'G' => engine.release(),
                b'D' => {
                    engine.disarm();
                    if let Some(data) = engine.snapshot().filter(|_| store) {
                        // Once per run, to spare the flash.
                        store = false;
                        let temporary = format!("{filter}.tmp");
                        if std::fs::write(&temporary, data).is_ok() {
                            let _ = std::fs::rename(&temporary, filter);
                        }
                    }
                }
                _ => {}
            }
        }
        let (audio, heard) = engine.step(&raw);
        if heard {
            say(format_args!("B"));
        }
        // Writes up to PIPE_BUF are atomic, so frames never lose alignment.
        queue.extend(audio.chunks(4096).map(<[u8]>::to_vec));
        while let Some(part) = queue.front() {
            match output.write(part) {
                Ok(_) => drop(queue.pop_front()),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
        while queue.len() > 12 {
            queue.pop_front();
        }
        blocks = blocks.wrapping_add(1);
        if blocks % 60 == 1 {
            let reduction = if engine.trained() {
                engine.reduction()
            } else {
                0.
            };
            say(format_args!("S {}", reduction.max(0.) as u32));
        }
    };
    let _ = child.kill();
    result
}

async fn run(name: &str, args: &[&str]) -> Option<String> {
    let output = timeout(
        Duration::from_secs(10),
        Command::new(name)
            .args(args)
            .kill_on_drop(true)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output(),
    )
    .await
    .ok()?
    .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}
async fn speech_pids() -> Vec<u32> {
    run("pidof", &["mipns-xiaomi"])
        .await
        .unwrap_or_default()
        .split_whitespace()
        .filter_map(|v| v.parse().ok())
        .collect()
}
async fn stop_speech() -> bool {
    for i in 0..12 {
        if speech_pids().await.is_empty() {
            return true;
        }
        if i == 7 {
            run("killall", &["-9", "mipns-xiaomi"]).await;
        }
        sleep(Duration::from_secs(1)).await;
    }
    false
}
/// Redirect only `pcm.noop`, the device the patched speech process opens.
fn redirect(asound: &str) -> Option<String> {
    let mut out = String::new();
    let mut lines = asound.lines();
    let mut found = false;
    while let Some(line) = lines.next() {
        if line.split_whitespace().next() == Some("pcm.noop") && line.trim_end().ends_with('{') {
            found = true;
            lines.by_ref().find(|l| l.starts_with('}'))?;
            out += &format!("pcm.noop {{\n type file\n slave.pcm \"Capture\"\n file \"/dev/null\"\n infile \"{DIR}/fifo\"\n format \"raw\"\n}}\n");
        } else {
            out += line;
            out.push('\n');
        }
    }
    (found && asound.contains("pcm.Capture") && asound.contains("channels 8")).then_some(out)
}

struct Worker {
    child: Child,
    lines: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
}
fn start_worker() -> Result<Worker> {
    let exe = std::env::current_exe().map_err(|_| "无法定位程序")?;
    let mut child = Command::new("nice")
        .args(["-n", "-10"])
        .arg(exe)
        .args(["--aec-worker", &format!("{DIR}/fifo"), FILTER])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "无法启动消回声进程")?;
    if let Some(pid) = child.id() {
        std::fs::write(format!("{DIR}/worker.pid"), pid.to_string())
            .map_err(|_| "无法写入临时目录")?;
    }
    let mut input = child.stdin.take().ok_or("无法控制消回声进程")?;
    let output = child.stdout.take().ok_or("无法读取消回声进程")?;
    let (commands, mut queue) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Some(b) = queue.recv().await {
            if input.write_all(&[b]).await.is_err() {
                break;
            }
        }
    });
    *LINK.lock().unwrap() = Some(Link {
        commands,
        ready: false,
    });
    Ok(Worker {
        child,
        lines: BufReader::new(output).lines(),
    })
}
impl Worker {
    /// Handle one line. Fails when the worker stops producing audio.
    async fn next(&mut self) -> Result<()> {
        let line = timeout(Duration::from_secs(5), self.lines.next_line())
            .await
            .map_err(|_| "麦克风无响应")?
            .ok()
            .flatten()
            .ok_or("消回声进程已退出")?;
        if line == "B" {
            HEARD.send_modify(|n| *n += 1);
        } else if let Some(v) = line.strip_prefix("S ").and_then(|v| v.parse().ok()) {
            REDUCTION.store(v, Ordering::Relaxed);
        }
        Ok(())
    }
}

struct Session {
    worker: Worker,
    speech: Child,
    guard: Child,
    /// Keeps the FIFO open so the reader never sees end of file.
    _fifo: std::fs::File,
}
/// The echo canceller relies on the microphone layout of this model.
fn supported() -> bool {
    std::fs::read_to_string("/usr/share/mico/version").is_ok_and(|v| {
        v.lines().any(|line| {
            let mut words = line.split_whitespace();
            words.next() == Some("option")
                && words.next() == Some("HARDWARE")
                && words.next().map(|w| w.trim_matches('\'')) == Some("LX06")
        })
    })
}
async fn engage() -> Result<Session> {
    if !supported() {
        return Err("仅支持 LX06");
    }
    for path in [SPEECH, SERVICE, ALSA, ASOUND] {
        if !Path::new(path).exists() {
            return Err("此音箱固件不支持");
        }
    }
    // A guard from a previous run may still be restoring native capture.
    for _ in 0..25 {
        if !Path::new(DIR).exists() {
            break;
        }
        sleep(Duration::from_secs(1)).await;
    }
    let pids = speech_pids().await;
    let [pid] = pids[..] else {
        return Err("小爱语音进程未就绪");
    };
    let args: Vec<String> = std::fs::read(format!("/proc/{pid}/cmdline"))
        .map_err(|_| "无法读取小爱语音进程")?
        .split(|b| *b == 0)
        .filter(|v| !v.is_empty())
        .map(|v| String::from_utf8_lossy(v).into_owned())
        .collect();
    if args.first().map(String::as_str) != Some(SPEECH) || args.iter().any(|v| v == "-v") {
        return Err("音箱正在通话或语音进程不兼容");
    }
    let asound = std::fs::read_to_string(ASOUND)
        .ok()
        .and_then(|v| redirect(&v))
        .ok_or("此音箱的录音配置不支持")?;
    let alsa = std::fs::read_to_string(ALSA)
        .ok()
        .filter(|v| v.contains("\"/etc/asound.conf\""))
        .ok_or("此音箱的录音配置不支持")?
        .replace("\"/etc/asound.conf\"", &format!("\"{DIR}/asound.conf\""));

    let _ = std::fs::remove_dir_all(DIR);
    let prepare = || -> std::io::Result<()> {
        std::fs::DirBuilder::new().mode(0o700).create(DIR)?;
        std::fs::write(format!("{DIR}/asound.conf"), &asound)?;
        std::fs::write(format!("{DIR}/alsa.conf"), &alsa)?;
        std::fs::write(format!("{DIR}/guard.sh"), GUARD)
    };
    prepare().map_err(|_| "无法写入临时目录")?;
    let fifo = format!("{DIR}/fifo");
    run("mkfifo", &[&fifo]).await.ok_or("无法创建音频管道")?;
    let hold = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(O_NONBLOCK)
        .open(&fifo)
        .map_err(|_| "无法打开音频管道")?;
    let mut worker = start_worker()?;
    if let Err(e) = worker.next().await {
        let _ = worker.child.kill().await;
        let _ = std::fs::remove_dir_all(DIR);
        return Err(e);
    }
    // Native capture is touched only from here on, with the guard in place.
    let guard = Command::new("sh")
        .args([format!("{DIR}/guard.sh"), std::process::id().to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    let Ok(guard) = guard else {
        let _ = worker.child.kill().await;
        let _ = std::fs::remove_dir_all(DIR);
        return Err("无法启动恢复守护");
    };
    run(SERVICE, &["stop"]).await;
    let stopped = stop_speech().await;
    let speech = Command::new("nice")
        .args(["-n", "-10"])
        .args(&args)
        .env("ALSA_CONFIG_PATH", format!("{DIR}/alsa.conf"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    let speech = match speech {
        Ok(child) if stopped => child,
        _ => {
            restore(worker, guard).await;
            return Err("无法重启小爱语音进程");
        }
    };
    let session = Session {
        worker,
        speech,
        guard,
        _fifo: hold,
    };
    Ok(session)
}
async fn restore(mut worker: Worker, mut guard: Child) {
    *LINK.lock().unwrap() = None;
    run("killall", &["mipns-xiaomi"]).await;
    stop_speech().await;
    let _ = worker.child.kill().await;
    run(SERVICE, &["start"]).await;
    let _ = guard.kill().await;
    let _ = std::fs::remove_dir_all(DIR);
}
async fn wanted(state: &Shared) -> bool {
    let c = state.lock().await;
    c.settings.enabled && c.settings.kws.barge_in
}
impl Session {
    async fn watch(&mut self, state: &Shared) -> Result<()> {
        let started = Instant::now();
        let mut restarts = 0;
        let mut announced = false;
        let mut checked = Instant::now();
        loop {
            // The worker reports about once per second.
            if self.worker.next().await.is_err() {
                *LINK.lock().unwrap() = None;
                let _ = self.worker.child.kill().await;
                restarts += 1;
                if restarts > 3 {
                    return Err("消回声进程反复退出");
                }
                self.worker = start_worker()?;
                if announced {
                    self.ready();
                }
                continue;
            }
            if checked.elapsed() < Duration::from_millis(900) {
                continue;
            }
            checked = Instant::now();
            if !wanted(state).await {
                return Ok(());
            }
            if !matches!(self.speech.try_wait(), Ok(None)) {
                return Err("小爱语音进程已退出");
            }
            if speech_pids().await.len() != 1 {
                return Err("录音已被系统接管");
            }
            if !announced && started.elapsed() > Duration::from_secs(3) {
                let connected = self.speech.id().is_some_and(|pid| {
                    std::fs::read_dir(format!("/proc/{pid}/fd")).is_ok_and(|fds| {
                        fds.flatten().any(|fd| {
                            std::fs::read_link(fd.path())
                                .is_ok_and(|p| p == Path::new(&format!("{DIR}/fifo")))
                        })
                    })
                });
                if !connected {
                    if started.elapsed() > Duration::from_secs(10) {
                        return Err("小爱语音进程未接入");
                    }
                    continue;
                }
                let payload = r#"{"src":3,"event":0}"#;
                run("ubus", &["call", "pnshelper", "event_notify", payload]).await;
                announced = true;
                self.ready();
                status::record("播报插话已就绪");
            }
        }
    }
    fn ready(&self) {
        if let Some(link) = LINK.lock().unwrap().as_mut() {
            link.ready = true
        }
        set("已就绪");
    }
}
pub async fn supervise(state: Shared) {
    let mut reported = "";
    loop {
        if !wanted(&state).await {
            set("已关闭");
            sleep(Duration::from_millis(500)).await;
            continue;
        }
        set("正在启动");
        let result = match engage().await {
            Ok(mut session) => {
                let result = session.watch(&state).await;
                set("正在恢复原生录音");
                restore(session.worker, session.guard).await;
                result
            }
            Err(e) => Err(e),
        };
        if let Err(e) = result {
            // Retries go on quietly while the cause stays the same.
            if e != reported {
                status::failure(e);
                reported = e;
            }
            set(e);
            for _ in 0..120 {
                if !wanted(&state).await {
                    break;
                }
                sleep(Duration::from_millis(500)).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const SAMPLE: &str = "pcm.dis {\n\ttype plug\n\tslave.pcm noop\n}\n\npcm.noop {\n    type plug\n    slave.pcm Capture\n}\n\npcm.Capture {\n    slave {\n            channels 8\n    }\n}\n";
    #[test]
    fn redirects_only_the_speech_device() {
        let out = redirect(SAMPLE).unwrap();
        assert!(out.contains("infile \"/tmp/xiaoai-aec/fifo\""));
        assert!(out.starts_with("pcm.dis {\n\ttype plug\n\tslave.pcm noop\n}\n"));
        assert!(out.contains("pcm.Capture {\n    slave {\n            channels 8"));
        assert_eq!(out.matches("pcm.noop {").count(), 1);
        assert!(redirect("pcm.Capture {\n channels 8\n}\n").is_none());
        assert!(redirect(&SAMPLE.replace("channels 8", "channels 4")).is_none());
    }
    #[tokio::test]
    async fn dropping_disarms_and_release_hands_over() {
        assert!(arm().is_none());
        let (commands, mut sent) = mpsc::unbounded_channel();
        *LINK.lock().unwrap() = Some(Link {
            commands,
            ready: true,
        });
        drop(arm().unwrap());
        let mut armed = arm();
        HEARD.send_modify(|n| *n += 1);
        timeout(Duration::from_secs(1), heard(&mut armed))
            .await
            .unwrap();
        armed.unwrap().release();
        *LINK.lock().unwrap() = None;
        let mut order = Vec::new();
        while let Ok(b) = sent.try_recv() {
            order.push(b)
        }
        assert_eq!(order, b"ADAG");
        assert!(timeout(Duration::from_millis(20), heard(&mut None))
            .await
            .is_err());
    }
}
