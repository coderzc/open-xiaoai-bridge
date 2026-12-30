//! Short sounds that tell the user whether the speaker is listening.
use std::process::Stdio;
use tokio::process::Command;

#[derive(Clone, Copy)]
pub enum Cue {
    /// Speak now.
    Listen,
    /// The question was received and sent to the agent.
    Sent,
    /// The conversation is over.
    End,
}

/// Start a cue without waiting for it. Uses aplay because the firmware holds
/// back miplayer while the native recognizer is listening.
pub fn play(cue: Cue) {
    let (name, audio): (&str, &[u8]) = match cue {
        Cue::Listen => ("listen", include_bytes!("../assets/cues/listen.wav")),
        Cue::Sent => ("sent", include_bytes!("../assets/cues/sent.wav")),
        Cue::End => ("end", include_bytes!("../assets/cues/end.wav")),
    };
    let path = std::env::temp_dir().join(format!("xiaoai-cue-{name}.wav"));
    if !std::fs::metadata(&path).is_ok_and(|m| m.len() == audio.len() as u64)
        && std::fs::write(&path, audio).is_err()
    {
        return;
    }
    tokio::spawn(async move {
        let _ = Command::new("aplay")
            .arg("-q")
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    });
}
