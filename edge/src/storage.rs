use std::{io, os::unix::fs::PermissionsExt};
use tokio::{fs, io::AsyncWriteExt};

pub async fn load(path: &str) -> io::Result<Option<Vec<u8>>> {
    let file = match fs::symlink_metadata(path).await {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    if !file.is_file() {
        return Err(io::Error::other("Expected a regular file"));
    }
    if file.permissions().mode() & 0o777 != 0o600 {
        fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).await?;
    }
    let bytes = fs::read(path).await?;
    if bytes.starts_with(b"XAE1") {
        return Err(io::Error::other("Encrypted prototype file detected. Restore it with the previous build before switching."));
    }
    Ok(Some(bytes))
}

pub async fn save(path: &str, data: &[u8]) -> io::Result<()> {
    let tmp = format!("{path}.tmp");
    let dir = fs::File::open(".").await?;
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .await?;
    let result = async {
        f.write_all(data).await?;
        f.sync_all().await?;
        fs::rename(&tmp, path).await
    }
    .await;
    if result.is_err() {
        let _ = fs::remove_file(tmp).await;
        return result;
    }
    if dir.sync_all().await.is_err() {
        eprintln!("[Storage] Directory sync failed after rename");
    }
    Ok(())
}
