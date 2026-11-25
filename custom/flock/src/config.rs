use std::{
    fs,
    net::SocketAddr,
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    str::FromStr,
    time::Duration,
};

use anyhow::{Context, Result, bail};
use iroh::{EndpointId, SecretKey};
use serde::Deserialize;

pub const DEFAULT_CONFIG_PATH: &str = "/etc/flock/config.toml";
pub const DEFAULT_IPC_SOCKET: &str = "/run/flock/ipc.sock";
pub const DEFAULT_ENDPOINT_ID_PATH: &str = "/var/lib/flock/endpoint_id";
pub const DEFAULT_MAX_CLIPBOARD_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Config {
    pub secret_key_path: PathBuf,
    pub endpoint_id_path: PathBuf,
    pub ipc_socket: PathBuf,
    pub cache_listen_addr: SocketAddr,
    pub harmonia_addr: SocketAddr,
    pub connect_timeout_ms: u64,
    pub clipboard_connect_timeout_ms: u64,
    pub backoff_secs: u64,
    pub max_clipboard_bytes: usize,
    pub mdns_service_name: String,
    pub peers: Vec<PeerConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PeerConfig {
    pub name: String,
    pub id: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            secret_key_path: PathBuf::from("/var/lib/flock/secret_key"),
            endpoint_id_path: PathBuf::from(DEFAULT_ENDPOINT_ID_PATH),
            ipc_socket: PathBuf::from(DEFAULT_IPC_SOCKET),
            cache_listen_addr: "127.0.0.1:5731".parse().unwrap(),
            harmonia_addr: "127.0.0.1:5000".parse().unwrap(),
            connect_timeout_ms: 200,
            clipboard_connect_timeout_ms: 2000,
            backoff_secs: 10,
            max_clipboard_bytes: DEFAULT_MAX_CLIPBOARD_BYTES,
            mdns_service_name: "flock".to_string(),
            peers: Vec::new(),
        }
    }
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        toml::from_str(&raw).with_context(|| format!("parsing config {}", path.display()))
    }

    pub fn connect_timeout(&self) -> Duration {
        Duration::from_millis(self.connect_timeout_ms)
    }

    pub fn clipboard_connect_timeout(&self) -> Duration {
        Duration::from_millis(self.clipboard_connect_timeout_ms)
    }

    pub fn backoff(&self) -> Duration {
        Duration::from_secs(self.backoff_secs)
    }
}

impl PeerConfig {
    pub fn endpoint_id(&self) -> Result<EndpointId> {
        EndpointId::from_str(&self.id)
            .with_context(|| format!("invalid endpoint id for peer '{}': {}", self.name, self.id))
    }
}

pub fn load_or_create_secret_key(path: &Path) -> Result<SecretKey> {
    if path.exists() {
        let bytes = fs::read(path)
            .with_context(|| format!("reading secret key {}", path.display()))?;
        if bytes.len() == 32 {
            let arr: [u8; 32] = bytes.try_into().unwrap();
            return Ok(SecretKey::from_bytes(&arr));
        }
        let trimmed = std::str::from_utf8(&bytes)
            .map(str::trim)
            .context("secret key is neither 32 raw bytes nor valid UTF-8")?;
        if let Ok(decoded) = data_encoding::HEXLOWER_PERMISSIVE.decode(trimmed.as_bytes())
            && decoded.len() == 32
        {
            let arr: [u8; 32] = decoded.try_into().unwrap();
            return Ok(SecretKey::from_bytes(&arr));
        }
        bail!("unexpected secret key format in {}", path.display());
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating key directory {}", parent.display()))?;
    }
    let key = SecretKey::generate();
    let hex = data_encoding::HEXLOWER.encode(&key.to_bytes());
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("creating secret key {}", path.display()))?;
    use std::io::Write;
    writeln!(file, "{hex}")?;
    Ok(key)
}

pub fn write_endpoint_id(path: &Path, id: EndpointId) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, format!("{id}\n"))
        .with_context(|| format!("writing endpoint id to {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o644))?;
    }
    Ok(())
}
