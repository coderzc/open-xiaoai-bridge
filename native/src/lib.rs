use open_xiaoai::services::audio::config::AudioConfig;
use open_xiaoai::services::connect::message::MessageManager;
use open_xiaoai::services::connect::rpc::RPC;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::json;
use server::AppServer;
use std::sync::{Arc, LazyLock, Mutex};
use tokio::sync::OnceCell;

pub mod macros;
pub mod opus;
pub mod python;
pub mod server;
pub mod tts;

// Replace the cell on reconnect so a delayed RPC can only initialize its own session.
static PLAYER: LazyLock<Mutex<Arc<OnceCell<()>>>> =
    LazyLock::new(|| Mutex::new(Arc::new(OnceCell::new())));

fn reset_player() {
    *PLAYER.lock().unwrap() = Arc::new(OnceCell::new());
}

/// Default playback AudioConfig (24kHz, 200ms buffer).
fn playback_config() -> AudioConfig {
    AudioConfig {
        pcm: "noop".into(),
        channels: 1,
        bits_per_sample: 16,
        sample_rate: 24000,
        period_size: 1200,
        buffer_size: 4800,
    }
}

/// Concurrent PCM producers share one startup RPC. Failed starts remain retryable.
async fn ensure_player_ready() -> bool {
    let player = PLAYER.lock().unwrap().clone();
    let started = player
        .get_or_try_init(|| async {
            // A queued caller may wake after a failed start on an old socket.
            if !Arc::ptr_eq(&player, &PLAYER.lock().unwrap()) {
                return Err(());
            }
            match RPC::instance()
                .call_remote("start_play", Some(json!(playback_config())), None)
                .await
            {
                Ok(response) if response.code == Some(0) => Ok(()),
                _ => Err(()),
            }
        })
        .await;
    started.is_ok() && Arc::ptr_eq(&player, &PLAYER.lock().unwrap())
}

#[pyfunction]
fn on_output_data(py: Python, data: Py<PyBytes>) -> PyResult<Bound<PyAny>> {
    let bytes = data.as_bytes(py).to_vec();
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        if !ensure_player_ready().await {
            return Ok(());
        }
        let _ = MessageManager::instance()
            .send_stream("play", bytes, None)
            .await;
        Ok(())
    })
}

#[pyfunction]
fn start_server(py: Python) -> PyResult<Bound<PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async {
        AppServer::run().await;
        Ok(())
    })
}

#[pyfunction]
fn run_shell(py: Python, script: String, timeout_millis: f64) -> PyResult<Bound<PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        let res = RPC::instance()
            .call_remote(
                "run_shell",
                Some(json!(script)),
                Some(timeout_millis as u64),
            )
            .await;
        let result = match res {
            Err(e) => format!("run_shell error: {}", e),
            Ok(res) => serde_json::to_string(&res.data.unwrap()).unwrap(),
        };
        Ok(result)
    })
}

/// Stop the remote aplay process (interrupts PCM audio playback immediately).
#[pyfunction]
fn stop_playing(py: Python) -> PyResult<Bound<PyAny>> {
    reset_player();
    pyo3_async_runtimes::tokio::future_into_py(py, async {
        let _ = RPC::instance()
            .call_remote("stop_play", None, None)
            .await;
        Ok(())
    })
}

/// Restart the remote aplay process for audio playback.
#[pyfunction]
fn start_playing(py: Python) -> PyResult<Bound<PyAny>> {
    reset_player();
    pyo3_async_runtimes::tokio::future_into_py(py, async {
        if !ensure_player_ready().await {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Failed to start audio player",
            ));
        }
        Ok(())
    })
}

/// Stop the remote arecord process (mutes the microphone).
#[pyfunction]
fn stop_recording(py: Python) -> PyResult<Bound<PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async {
        let _ = RPC::instance()
            .call_remote("stop_recording", None, None)
            .await;
        Ok(())
    })
}

/// Restart the remote arecord process (unmutes the microphone).
#[pyfunction]
fn start_recording(py: Python) -> PyResult<Bound<PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async {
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
        Ok(())
    })
}



#[pymodule]
fn open_xiaoai_server(_py: Python, m: Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(start_server, &m)?)?;
    m.add_function(wrap_pyfunction!(on_output_data, &m)?)?;
    m.add_function(wrap_pyfunction!(run_shell, &m)?)?;
    m.add_function(wrap_pyfunction!(stop_playing, &m)?)?;
    m.add_function(wrap_pyfunction!(start_playing, &m)?)?;
    m.add_function(wrap_pyfunction!(stop_recording, &m)?)?;
    m.add_function(wrap_pyfunction!(start_recording, &m)?)?;
    crate::opus::init_module(&m)?;
    crate::python::init_module(&m)?;
    crate::tts::init_module(&m)?;
    Ok(())
}

#[cfg(test)]
mod player_tests {
    use super::*;
    use open_xiaoai::services::connect::data::Response;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn player_retries_failures_and_restarts_for_a_new_connection() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        RPC::instance()
            .init(move |request| {
                let attempt = counter.fetch_add(1, Ordering::SeqCst);
                async move {
                    assert_eq!(request.command, "start_play");
                    tokio::spawn(async move {
                        let mut response = Response::success();
                        response.id = request.id;
                        if attempt == 0 {
                            response.code = Some(1);
                        }
                        RPC::instance().on_response(response).await;
                    });
                    Ok(())
                }
            })
            .await;
        reset_player();
        assert!(!ensure_player_ready().await);
        let ready = tokio::join!(ensure_player_ready(), ensure_player_ready());
        assert_eq!(ready, (true, true));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        reset_player();
        assert!(ensure_player_ready().await);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        RPC::instance().dispose().await;
        reset_player();
    }
}
