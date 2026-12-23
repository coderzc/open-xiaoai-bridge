use crate::python::PythonManager;
use open_xiaoai::base::{AppError, VERSION};
use open_xiaoai::services::audio::config::AudioConfig;
use open_xiaoai::services::connect::data::{Event, Request, Response, Stream};
use open_xiaoai::services::connect::handler::MessageHandler;
use open_xiaoai::services::connect::message::{MessageManager, WsStream};
use open_xiaoai::services::connect::rpc::RPC;
use open_xiaoai::services::speaker::SpeakerManager;
use open_xiaoai::utils::task::TaskManager;
use pyo3::types::PyBytes;
use pyo3::types::PyString;
use pyo3::Python;
use serde_json::json;
use std::env;
use std::net::{Shutdown, SocketAddr, TcpStream as ShutdownSocket};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio::task::{JoinHandle, JoinSet};
use tokio::time::{timeout, Duration};
use tokio_tungstenite::{accept_async, accept_hdr_async};

pub struct AppServer;

struct ActiveConnection {
    addr: std::net::SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: JoinHandle<()>,
}

impl ActiveConnection {
    async fn stop(mut self) {
        if let Some(shutdown_tx) = self.shutdown_tx.take() {
            let _ = shutdown_tx.send(());
        }

        if timeout(Duration::from_secs(2), &mut self.task)
            .await
            .is_err()
        {
            self.task.abort();
            let _ = self.task.await;
        }
    }
}

const MAX_HANDSHAKES: usize = 16;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

struct TransportGuard(ShutdownSocket);

impl Drop for TransportGuard {
    fn drop(&mut self) {
        // Also interrupt pending writes if the session task is aborted during init.
        let _ = self.0.shutdown(Shutdown::Both);
    }
}

struct Candidate {
    addr: SocketAddr,
    ws: WsStream,
    socket: TransportGuard,
}

impl Candidate {
    async fn authenticate(
        stream: TcpStream,
        addr: SocketAddr,
        token: String,
    ) -> Result<Self, String> {
        // Keep a handle that can interrupt writes owned by independent RPC and PCM tasks.
        let socket = stream.into_std().map_err(|e| e.to_string())?;
        let stream = socket
            .try_clone()
            .and_then(TcpStream::from_std)
            .map_err(|e| e.to_string())?;
        let ws = timeout(HANDSHAKE_TIMEOUT, AppServer::connect(stream, token))
            .await
            .map_err(|_| "WebSocket handshake timed out".to_string())?
            .map_err(|e| e.to_string())?;
        Ok(Self {
            addr,
            ws,
            socket: TransportGuard(socket),
        })
    }
}

/// Check if audio input is enabled via environment variable.
/// Supports: "true"/"false", "1"/"0", "yes"/"no", etc.
/// Defaults to true if not set or invalid.
fn is_audio_input_enabled() -> bool {
    match env::var("AUDIO_INPUT_ENABLE") {
        Ok(val) => {
            let val = val.trim().to_lowercase();
            matches!(val.as_str(), "true" | "1" | "yes" | "on")
        }
        Err(_) => true,
    }
}

async fn test() -> Result<(), AppError> {
    SpeakerManager::play_text("已连接").await?;

    // Only start recording if audio input is enabled
    if is_audio_input_enabled() {
        let _ = RPC::instance()
            .call_remote(
                "start_recording",
                Some(json!(AudioConfig {
                    pcm: "noop".into(),
                    channels: 1,
                    bits_per_sample: 16,
                    sample_rate: 16000,
                    period_size: 1440 / 4,
                    buffer_size: 1440,
                })),
                None,
            )
            .await;
    }

    // aplay is started lazily by ensure_player_ready() on first audio send,
    // avoiding empty-buffer underruns from idling aplay processes.

    Ok(())
}

impl AppServer {
    async fn connect(stream: TcpStream, expected_token: String) -> Result<WsStream, AppError> {
        if !expected_token.is_empty() {
            use tokio_tungstenite::tungstenite::handshake::server::{
                ErrorResponse, Request, Response,
            };
            let ws_stream = accept_hdr_async(stream, move |req: &Request, response: Response| {
                let auth = req
                    .headers()
                    .get("Authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("");
                if auth != format!("Bearer {}", expected_token) {
                    let error: ErrorResponse =
                        tokio_tungstenite::tungstenite::http::Response::builder()
                            .status(401)
                            .body(Some("Unauthorized".to_string()))
                            .unwrap();
                    return Err(error);
                }
                Ok(response)
            })
            .await?;
            Ok(WsStream::Server(ws_stream))
        } else {
            let ws_stream = accept_async(stream).await?;
            Ok(WsStream::Server(ws_stream))
        }
    }

    pub async fn run() {
        let addr = "0.0.0.0:4399";
        let listener = TcpListener::bind(&addr)
            .await
            .expect(format!("[AppServer] ❌ 绑定地址失败: {}", &addr).as_str());
        crate::pylog!("[AppServer] ✅ 已启动: {:?}", addr);
        let mut pending = JoinSet::new();
        let mut accepted = 0_u64;
        let mut latest_authenticated = 0;
        let mut active: Option<ActiveConnection> = None;
        loop {
            tokio::select! {
                result = listener.accept(), if pending.len() < MAX_HANDSHAKES => {
                    let (stream, addr) = match result {
                        Ok(pair) => pair,
                        Err(err) => {
                            crate::pylog!("[AppServer] Accept failed: {}", err);
                            tokio::time::sleep(Duration::from_millis(100)).await;
                            continue;
                        }
                    };
                    let token = env::var("OPEN_XIAOAI_TOKEN").unwrap_or_default();
                    accepted += 1;
                    pending.spawn(async move {
                        (accepted, addr, Candidate::authenticate(stream, addr, token).await)
                    });
                }
                Some(result) = pending.join_next(), if !pending.is_empty() => {
                    let candidate = match result {
                        // A slower handshake must not replace a newer authenticated session.
                        Ok((id, _, Ok(candidate))) if id > latest_authenticated => {
                            latest_authenticated = id;
                            candidate
                        }
                        Ok((_, _, Ok(_))) => continue,
                        Ok((_, addr, Err(err))) => {
                            crate::pylog!("[AppServer] Handshake rejected: {} ({})", addr, err);
                            continue;
                        }
                        Err(err) => {
                            crate::pylog!("[AppServer] Handshake task failed: {}", err);
                            continue;
                        }
                    };
                    if let Some(previous) = active.take() {
                        crate::pylog!("[AppServer] Closing previous session: {}", previous.addr);
                        previous.stop().await;
                    }
                    let (shutdown_tx, shutdown_rx) = oneshot::channel();
                    active = Some(ActiveConnection {
                        addr: candidate.addr,
                        shutdown_tx: Some(shutdown_tx),
                        task: tokio::spawn(Self::handle_connection(candidate, shutdown_rx)),
                    });
                }
            }
        }
    }

    async fn handle_connection(candidate: Candidate, mut shutdown_rx: oneshot::Receiver<()>) {
        let Candidate {
            addr,
            ws: ws_stream,
            socket,
        } = candidate;
        crate::pylog!("[AppServer] ✅ 已连接: {:?}", addr);
        AppServer::init(ws_stream).await;
        tokio::select! {
            result = MessageManager::instance().process_messages() => {
                if let Err(e) = result {
                    crate::pylog!("[AppServer] ❌ 消息处理异常: {}", e);
                }
            }
            _ = &mut shutdown_rx => {
                crate::pylog!("[AppServer] ⚠️ 连接被新会话抢占: {}", addr);
            }
        }
        // Wake a stalled send before dispose tries to acquire the shared writer lock.
        drop(socket);
        AppServer::dispose().await;
        crate::pylog!("[AppServer] ❌ 已断开连接");
    }

    async fn init(ws_stream: WsStream) {
        crate::tts::cancel_playback_session();
        crate::reset_player();
        MessageManager::instance().init(ws_stream).await;
        MessageHandler::<Event>::instance()
            .set_handler(on_event)
            .await;
        MessageHandler::<Stream>::instance()
            .set_handler(on_stream)
            .await;

        let rpc = RPC::instance();
        rpc.add_command("get_version", get_version).await;

        let test = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            let _ = test().await;
        });
        TaskManager::instance().add("test", test).await;
    }

    async fn dispose() {
        TaskManager::instance().dispose("test").await;
        MessageManager::instance().dispose().await;
    }
}

async fn get_version(_: Request) -> Result<Response, AppError> {
    let data = json!(VERSION.to_string());
    Ok(Response::from_data(data))
}

async fn on_stream(stream: Stream) -> Result<(), AppError> {
    let Stream { tag, bytes, .. } = stream;
    match tag.as_str() {
        "record" => {
            let data = Python::with_gil(|py| PyBytes::new(py, &bytes).into());
            PythonManager::instance().call_fn("on_input_data", Some(data))?;
        }
        _ => {}
    }
    Ok(())
}

async fn on_event(event: Event) -> Result<(), AppError> {
    let event_json = serde_json::to_string(&event)?;
    let data = Python::with_gil(|py| PyString::new(py, &event_json).into());
    PythonManager::instance().call_fn("on_event", Some(data))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::ActiveConnection;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use tokio::sync::oneshot;
    use tokio::time::{sleep, Duration, Instant};

    fn loopback_addr(port: u16) -> std::net::SocketAddr {
        std::net::SocketAddr::from(([127, 0, 0, 1], port))
    }

    #[tokio::test]
    async fn active_connection_stop_gracefully_joins_task() {
        let exited = Arc::new(AtomicBool::new(false));
        let exited_clone = exited.clone();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let _ = shutdown_rx.await;
            exited_clone.store(true, Ordering::SeqCst);
        });

        let connection = ActiveConnection {
            addr: loopback_addr(1),
            shutdown_tx: Some(shutdown_tx),
            task,
        };
        connection.stop().await;

        assert!(exited.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn active_connection_stop_aborts_hung_task_after_timeout() {
        let task = tokio::spawn(async move {
            sleep(Duration::from_secs(60)).await;
        });

        let connection = ActiveConnection {
            addr: loopback_addr(2),
            shutdown_tx: None,
            task,
        };
        let start = Instant::now();
        connection.stop().await;

        assert!(start.elapsed() < Duration::from_secs(5));
    }

    async fn socket_pair() -> (super::TcpStream, super::TcpStream) {
        let listener = super::TcpListener::bind(loopback_addr(0)).await.unwrap();
        let client = super::TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (server, _) = listener.accept().await.unwrap();
        (server, client)
    }

    #[tokio::test]
    async fn only_authenticated_handshakes_produce_candidates() {
        use tokio_tungstenite::tungstenite::client::IntoClientRequest;
        for authorized in [false, true] {
            let (server, client) = socket_pair().await;
            let addr = server.peer_addr().unwrap();
            let mut req = "ws://localhost/".into_client_request().unwrap();
            if authorized {
                req.headers_mut()
                    .insert("Authorization", "Bearer test".parse().unwrap());
            }
            let (candidate, handshake) = tokio::join!(
                super::Candidate::authenticate(server, addr, "test".into()),
                tokio_tungstenite::client_async(req, client)
            );
            assert_eq!(candidate.is_ok(), authorized);
            assert_eq!(handshake.is_ok(), authorized);
        }
    }

    #[tokio::test]
    async fn shutdown_interrupts_an_independent_blocked_writer() {
        use tokio::io::AsyncWriteExt;
        let (server, _unread_client) = socket_pair().await;
        let socket = server.into_std().unwrap();
        let mut writer = super::TcpStream::from_std(socket.try_clone().unwrap()).unwrap();
        let guard = super::TransportGuard(socket);
        let write = tokio::spawn(async move {
            let block = vec![0; 65536];
            loop {
                if let Err(err) = writer.write_all(&block).await {
                    return err;
                }
            }
        });
        sleep(Duration::from_millis(100)).await;
        assert!(!write.is_finished());
        drop(guard);
        super::timeout(Duration::from_secs(1), write)
            .await
            .unwrap()
            .unwrap();
    }
}
