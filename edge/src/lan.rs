use axum::{
    extract::Request,
    http::{header, HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    Json, Router,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use hyper_util::{rt::TokioIo, service::TowerToHyperService};
use ring::digest::{digest, SHA256};

use serde::Deserialize;
use std::{
    net::Ipv4Addr,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    net::TcpListener,
    sync::Semaphore,
    time::{sleep, timeout},
};
use tokio_rustls::{
    rustls::{pki_types::PrivatePkcs8KeyDer, ServerConfig},
    TlsAcceptor,
};

/// Digest of the admin's Basic header. Shared so a new password works at once.
static LOGIN: Mutex<Option<[u8; 32]>> = Mutex::new(None);
fn login() -> Option<[u8; 32]> {
    *LOGIN.lock().unwrap()
}
const HTTPS_PORT: u16 = 9443;
const HTTP_PORT: u16 = 9080;

#[derive(Deserialize)]
struct Lan {
    /// Fixed address. Without it any private address of the speaker works.
    ip: Option<Ipv4Addr>,
    /// Certificate and key. Without them only HTTP is available.
    cert: Option<String>,
    key: Option<String>,
    auth_sha256: String,
}

async fn authorize(
    mut req: Request,
    next: Next,
    host: String,
    scheme: &'static str,
    setup: bool,
) -> Response {
    let h = req.headers();
    if h.get(header::HOST).and_then(|v| v.to_str().ok()) != Some(host.as_str())
        || h.get(header::ORIGIN)
            .is_some_and(|v| v != format!("{scheme}://{host}").as_str())
        || h.get("sec-fetch-site")
            .is_some_and(|v| v == "cross-site" && req.method() != "GET")
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let user = req.uri().path().starts_with("/api/v1/user/");
    if let Err(code) = super::tokens::allowed(h, user, login(), setup).await {
        if code == StatusCode::FORBIDDEN {
            return code.into_response();
        }
        return (
            StatusCode::UNAUTHORIZED,
            [(
                header::WWW_AUTHENTICATE,
                "Basic realm=\"XiaoAI Bridge Edge\"",
            )],
        )
            .into_response();
    }
    // Only authenticated requests from the configured origin reach the local router.
    req.headers_mut().remove(header::AUTHORIZATION);
    req.headers_mut()
        .insert(header::HOST, header::HeaderValue::from_static("localhost"));
    let mut response = next.run(req).await;
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-store"),
    );
    response.headers_mut().insert(
        header::X_FRAME_OPTIONS,
        header::HeaderValue::from_static("DENY"),
    );
    response
}

pub async fn serve(router: Router) -> Result<(), Box<dyn std::error::Error>> {
    let Some(bytes) = super::storage::load("lan.json").await? else {
        return Ok(());
    };
    let cfg: Lan = serde_json::from_slice(&bytes)?;
    if cfg.ip.is_some_and(|ip| !ip.is_private()) {
        return Err("Expected private IPv4 address".into());
    }
    let hash: [u8; 32] = STANDARD
        .decode(cfg.auth_sha256)?
        .try_into()
        .map_err(|_| "Invalid digest")?;
    let acceptor = match (cfg.cert, cfg.key) {
        (Some(cert), Some(key)) => {
            #[allow(deprecated, reason = "Use the existing ring backend on ARMv7")]
            let tls = ServerConfig::builder_with_provider(
                tokio_rustls::rustls::crypto::ring::default_provider().into(),
            )
            .with_safe_default_protocol_versions()?
            .with_no_client_auth()
            .with_single_cert(
                vec![STANDARD.decode(cert)?.into()],
                PrivatePkcs8KeyDer::from(STANDARD.decode(key)?).into(),
            )?;
            Some(TlsAcceptor::from(Arc::new(tls)))
        }
        _ => None,
    };
    *LOGIN.lock().unwrap() = Some(hash);
    let ip = cfg.ip;
    let Some(acceptor) = acceptor else {
        listen(router, ip, None).await?;
        return Ok(());
    };
    if tokio::fs::try_exists("lan-http.enabled").await? {
        let http_router = router.clone();
        tokio::spawn(async move {
            if listen(http_router, ip, None).await.is_err() {
                eprintln!("[LAN] HTTP listener unavailable");
            }
        });
    }
    listen(router, ip, Some(acceptor)).await?;
    Ok(())
}

async fn listen(
    router: Router,
    fixed: Option<Ipv4Addr>,
    acceptor: Option<TlsAcceptor>,
) -> std::io::Result<()> {
    let (scheme, port) = if acceptor.is_some() {
        ("https", HTTPS_PORT)
    } else {
        ("http", HTTP_PORT)
    };
    let bind_ip = fixed.unwrap_or(Ipv4Addr::UNSPECIFIED);
    // Network setup may finish after the boot script starts.
    let listener = loop {
        match TcpListener::bind((bind_ip, port)).await {
            Ok(listener) => break listener,
            Err(e) if e.kind() == std::io::ErrorKind::AddrNotAvailable => {
                sleep(Duration::from_secs(5)).await
            }
            Err(e) => return Err(e),
        }
    };
    let slots = Arc::new(Semaphore::new(12));
    loop {
        let (tcp, peer) = listener.accept().await?;
        let (std::net::IpAddr::V4(ip), Ok(std::net::SocketAddr::V4(own))) =
            (peer.ip(), tcp.local_addr())
        else {
            continue;
        };
        let own = *own.ip();
        if !own.is_private() || ip.octets()[..3] != own.octets()[..3] {
            continue;
        }
        let Ok(permit) = slots.clone().try_acquire_owned() else {
            continue;
        };
        let tls = acceptor.clone();
        // The address can change with DHCP, so take it from the connection.
        let host = format!("{own}:{port}");
        let app = router.clone().layer(middleware::from_fn(move |req, next| {
            authorize(req, next, host.clone(), scheme, false)
        }));
        tokio::spawn(async move {
            let _permit = permit;
            if let Some(tls) = tls {
                if let Ok(Ok(stream)) = timeout(Duration::from_secs(8), tls.accept(tcp)).await {
                    serve_connection(stream, app).await;
                }
            } else {
                serve_connection(tcp, app).await;
            }
        });
    }
}

async fn serve_connection(
    stream: impl tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
    app: Router,
) {
    let conn = hyper::server::conn::http1::Builder::new()
        .max_buf_size(32768)
        .serve_connection(TokioIo::new(stream), TowerToHyperService::new(app));
    let _ = timeout(Duration::from_secs(120), conn).await;
}

pub async fn local(router: Router) -> Result<Router, Box<dyn std::error::Error>> {
    let mut hash = None;
    if let Some(bytes) = super::storage::load("lan.json").await? {
        let cfg: Lan = serde_json::from_slice(&bytes)?;
        hash = Some(
            STANDARD
                .decode(cfg.auth_sha256)?
                .try_into()
                .map_err(|_| "Invalid digest")?,
        );
    }
    let setup = hash.is_none() && std::env::args().any(|v| v == "--local-admin");
    if hash.is_some() {
        *LOGIN.lock().unwrap() = hash;
    }
    Ok(
        router.layer(middleware::from_fn(move |req: Request, next| async move {
            if super::check_host(req.headers()).is_err() {
                return StatusCode::FORBIDDEN.into_response();
            }
            let host = req
                .headers()
                .get(header::HOST)
                .unwrap()
                .to_str()
                .unwrap()
                .to_owned();
            authorize(req, next, host, "http", setup).await
        })),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Credentials {
    current_username: String,
    current_password: String,
    username: String,
    password: String,
}
fn header_digest(username: &str, password: &str) -> [u8; 32] {
    let header = format!(
        "Basic {}",
        STANDARD.encode(format!("{username}:{password}"))
    );
    digest(&SHA256, header.as_bytes())
        .as_ref()
        .try_into()
        .expect("SHA-256 is 32 bytes")
}
/// `--new-login`: create or replace the web login and print it once.
pub async fn new_login() -> Result<(), Box<dyn std::error::Error>> {
    // Letters and digits that are hard to confuse when typed on a phone.
    const LETTERS: &[u8; 32] = b"abcdefghijkmnpqrstuvwxyz23456789";
    let mut random = [0; 12];
    ring::rand::SecureRandom::fill(&ring::rand::SystemRandom::new(), &mut random)
        .map_err(|_| "Random source unavailable")?;
    let password: String = random
        .iter()
        .map(|b| LETTERS[*b as usize % LETTERS.len()] as char)
        .collect();
    let mut file = match super::storage::load("lan.json").await? {
        Some(bytes) => serde_json::from_slice(&bytes)?,
        None => serde_json::json!({}),
    };
    file["auth_sha256"] = STANDARD.encode(header_digest("admin", &password)).into();
    super::storage::save("lan.json", file.to_string().as_bytes()).await?;
    println!("admin\n{password}");
    Ok(())
}
/// Printable ASCII only: browsers disagree on how to encode anything else.
fn usable(value: &str, min: usize, max: usize) -> bool {
    (min..=max).contains(&value.len()) && value.bytes().all(|b| b.is_ascii_graphic())
}
/// Change the web login. The certificate and address stay as they are.
pub async fn password(
    headers: HeaderMap,
    Json(c): Json<Credentials>,
) -> Result<StatusCode, super::Error> {
    super::check_host(&headers)?;
    static CHANGE: Semaphore = Semaphore::const_new(1);
    let _one = CHANGE.acquire().await;
    let failed = (
        StatusCode::INTERNAL_SERVER_ERROR,
        "写入失败，请检查目录权限和空间",
    );
    let Some(current) = login() else {
        return Err(super::invalid("这台音箱没有启用网页登录"));
    };
    if header_digest(&c.current_username, &c.current_password) != current {
        // Slows down guessing from a session that is already open.
        sleep(Duration::from_secs(1)).await;
        return Err(super::invalid("当前用户名或密码不对"));
    }
    if !usable(&c.username, 1, 32) || c.username.contains(':') {
        return Err(super::invalid(
            "用户名用 1–32 个英文、数字或符号，不含冒号和空格",
        ));
    }
    if !usable(&c.password, 8, 128) {
        return Err(super::invalid("密码用 8–128 个英文、数字或符号，不含空格"));
    }
    let bytes = super::storage::load("lan.json")
        .await
        .map_err(|_| failed)?
        .ok_or(failed)?;
    let mut file: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| failed)?;
    let next = header_digest(&c.username, &c.password);
    file["auth_sha256"] = STANDARD.encode(next).into();
    super::storage::save("lan.json", file.to_string().as_bytes())
        .await
        .map_err(|_| failed)?;
    *LOGIN.lock().unwrap() = Some(next);
    Ok(StatusCode::NO_CONTENT)
}
