//! Client for `btrfs-ro-proxyd` over `/run/flock-disk/btrfs-ro.sock` (length-prefixed postcard).
//!
//! Each worker thread can open its own `ProxyClient` connection so multi-core sharded
//! Btrfs tree scans run concurrently with zero lock contention.

use serde::{Deserialize, Serialize};
use std::io::{self, Read, Write};
use std::mem::size_of;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use crate::btrfs_sys::{FsHealth, SearchHeader};

#[cfg(test)]
mod properties;

pub const DEFAULT_PROXY_SOCKET: &str = "/run/flock-disk/btrfs-ro.sock";
const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
const SOCKET_IO_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Serialize, Deserialize)]
enum ProxyRequest {
    Health,
    InoLookup {
        tree_id: u64,
        objectid: u64,
    },
    TreeSearchStream {
        tree_id: u64,
        min_objectid: u64,
        max_objectid: u64,
        min_transid: u64,
        types: Vec<u32>,
    },
    ProbeMaxObjectid {
        tree_id: u64,
    },
    LogicalInoV2 {
        logical: u64,
        ignore_offset: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum ProxyResponse {
    Error(String),
    Health(FsHealth),
    InoLookup(String),
    SearchChunk(Vec<u8>),
    SearchDone,
    MaxObjectid(u64),
    LogicalIno(Vec<(u64, u64, u64)>),
}

fn write_frame<W: Write, T: Serialize>(w: &mut W, msg: &T) -> io::Result<()> {
    let payload = postcard::to_allocvec(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    let len: u32 = payload
        .len()
        .try_into()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "frame too large"))?;
    w.write_all(&len.to_be_bytes())?;
    w.write_all(&payload)?;
    w.flush()
}

fn read_frame<R: Read, T: for<'de> Deserialize<'de>>(r: &mut R) -> io::Result<T> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame length {len} exceeds limit"),
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    postcard::from_bytes(&buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
}

pub struct ProxyClient {
    stream: UnixStream,
}

impl ProxyClient {
    pub fn connect(socket_path: &Path) -> io::Result<Self> {
        let stream = UnixStream::connect(socket_path)?;
        stream.set_read_timeout(Some(SOCKET_IO_TIMEOUT))?;
        stream.set_write_timeout(Some(SOCKET_IO_TIMEOUT))?;
        Ok(Self { stream })
    }

    pub fn health(&mut self) -> io::Result<FsHealth> {
        write_frame(&mut self.stream, &ProxyRequest::Health)?;
        match read_frame::<_, ProxyResponse>(&mut self.stream)? {
            ProxyResponse::Health(h) => Ok(h),
            ProxyResponse::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected response: {other:?}"),
            )),
        }
    }

    pub fn ino_lookup(&mut self, tree_id: u64, objectid: u64) -> io::Result<String> {
        write_frame(
            &mut self.stream,
            &ProxyRequest::InoLookup { tree_id, objectid },
        )?;
        match read_frame::<_, ProxyResponse>(&mut self.stream)? {
            ProxyResponse::InoLookup(s) => Ok(s),
            ProxyResponse::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected response: {other:?}"),
            )),
        }
    }

    #[allow(dead_code)]
    pub fn probe_max_objectid(&mut self, tree_id: u64) -> io::Result<u64> {
        write_frame(&mut self.stream, &ProxyRequest::ProbeMaxObjectid { tree_id })?;
        match read_frame::<_, ProxyResponse>(&mut self.stream)? {
            ProxyResponse::MaxObjectid(m) => Ok(m),
            ProxyResponse::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected response: {other:?}"),
            )),
        }
    }

    #[allow(dead_code)]
    pub fn logical_ino_v2(
        &mut self,
        logical: u64,
        ignore_offset: bool,
    ) -> io::Result<Vec<(u64, u64, u64)>> {
        write_frame(
            &mut self.stream,
            &ProxyRequest::LogicalInoV2 {
                logical,
                ignore_offset,
            },
        )?;
        match read_frame::<_, ProxyResponse>(&mut self.stream)? {
            ProxyResponse::LogicalIno(v) => Ok(v),
            ProxyResponse::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected response: {other:?}"),
            )),
        }
    }

    pub fn search_types<F>(
        &mut self,
        tree_id: u64,
        min_objectid: u64,
        max_objectid: u64,
        min_transid: u64,
        types: &[u32],
        mut on_item: F,
    ) -> io::Result<()>
    where
        F: FnMut(&SearchHeader, &[u8]),
    {
        write_frame(
            &mut self.stream,
            &ProxyRequest::TreeSearchStream {
                tree_id,
                min_objectid,
                max_objectid,
                min_transid,
                types: types.to_vec(),
            },
        )?;

        let hdr_sz = size_of::<SearchHeader>();
        loop {
            match read_frame::<_, ProxyResponse>(&mut self.stream)? {
                ProxyResponse::SearchChunk(chunk) => {
                    let mut off = 0usize;
                    while off < chunk.len() {
                        if off + hdr_sz > chunk.len() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "truncated search header in proxy chunk (tree={tree_id}, rem={})",
                                    chunk.len() - off
                                ),
                            ));
                        }
                        let sh = unsafe {
                            std::ptr::read_unaligned(chunk.as_ptr().add(off) as *const SearchHeader)
                        };
                        off += hdr_sz;
                        let len = sh.len as usize;
                        if off.checked_add(len).is_none_or(|end| end > chunk.len()) {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "truncated search item payload in proxy chunk (tree={tree_id}, obj={}, len={len}, rem={})",
                                    sh.objectid,
                                    chunk.len() - off
                                ),
                            ));
                        }
                        on_item(&sh, &chunk[off..off + len]);
                        off += len;
                    }
                }
                ProxyResponse::SearchDone => return Ok(()),
                ProxyResponse::Error(e) => return Err(io::Error::other(e)),
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unexpected stream response: {other:?}"),
                    ));
                }
            }
        }
    }
}
