//! Minimal, strictly read-only Btrfs ioctl proxy (`btrfs-ro-proxyd`).
//!
//! Runs with `CAP_SYS_ADMIN` under a read-only systemd sandbox (`ProtectSystem=strict`,
//! `PrivateNetwork=true`) and exposes ONLY read-only Btrfs metadata ioctls over a local
//! Unix socket (`/run/flock-disk/btrfs-ro.sock`, mode `0660`, group `users`) using
//! length-prefixed `postcard` frames.
//!
//! Supports unlimited concurrent client connections (one thread per connection) so
//! unprivileged userspace indexers can parallelize multi-core tree scans freely.

use serde::{Deserialize, Serialize};
use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::mem::size_of;
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

const DEFAULT_SOCKET: &str = "/run/flock-disk/btrfs-ro.sock";
const SEARCH_BUF_BYTES: usize = 4 * 1024 * 1024;
const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Length-prefixed postcard wire protocol
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ProxyRequest {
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
        /// Sorted Btrfs key types to include (e.g. [1, 96, 108]).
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FsHealthDto {
    pub fsid: [u8; 16],
    pub device_size: u64,
    pub device_allocated: u64,
    pub device_unallocated: u64,
    pub data_total: u64,
    pub data_used: u64,
    pub metadata_total: u64,
    pub metadata_used: u64,
    pub metadata_ratio: u64,
    pub system_total: u64,
    pub system_used: u64,
    pub global_reserve_total: u64,
    pub global_reserve_used: u64,
    pub statfs_avail: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ProxyResponse {
    Error(String),
    Health(FsHealthDto),
    InoLookup(String),
    /// One chunk of packed `[SearchHeader (32B LE) + item_bytes...]` for `TreeSearchStream`.
    SearchChunk(Vec<u8>),
    /// End-of-stream marker for `TreeSearchStream`.
    SearchDone,
    MaxObjectid(u64),
    /// `(inum, offset, root)` triples referencing a logical extent address.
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
    Ok(())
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

// ---------------------------------------------------------------------------
// Linux 6.18 Btrfs UAPI ioctls
// ---------------------------------------------------------------------------

const BTRFS_IOCTL_MAGIC: u64 = 0x94;
const IOC_WRITE: u64 = 1;
const IOC_READ: u64 = 2;
const IOC_RW: u64 = IOC_READ | IOC_WRITE;

const fn ioc(dir: u64, ty: u64, nr: u64, size: usize) -> u64 {
    (dir << 30) | ((size as u64) << 16) | (ty << 8) | nr
}

const BTRFS_FIRST_FREE_OBJECTID: u64 = 256;
const BTRFS_LAST_FREE_OBJECTID: u64 = u64::MAX - 255;

const BTRFS_BLOCK_GROUP_DATA: u64 = 1 << 0;
const BTRFS_BLOCK_GROUP_SYSTEM: u64 = 1 << 1;
const BTRFS_BLOCK_GROUP_METADATA: u64 = 1 << 2;
const BTRFS_BLOCK_GROUP_RAID1: u64 = 1 << 4;
const BTRFS_BLOCK_GROUP_DUP: u64 = 1 << 5;
const BTRFS_BLOCK_GROUP_RAID10: u64 = 1 << 6;
const BTRFS_BLOCK_GROUP_RAID1C3: u64 = 1 << 9;
const BTRFS_BLOCK_GROUP_RAID1C4: u64 = 1 << 10;
const BTRFS_SPACE_INFO_GLOBAL_RSV: u64 = 1 << 49;

const BTRFS_LOGICAL_INO_ARGS_IGNORE_OFFSET: u64 = 1 << 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SearchKey {
    tree_id: u64,
    min_objectid: u64,
    max_objectid: u64,
    min_offset: u64,
    max_offset: u64,
    min_transid: u64,
    max_transid: u64,
    min_type: u32,
    max_type: u32,
    nr_items: u32,
    unused: u32,
    unused1: u64,
    unused2: u64,
    unused3: u64,
    unused4: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SearchArgsV2Header {
    key: SearchKey,
    buf_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SearchHeader {
    transid: u64,
    objectid: u64,
    offset: u64,
    ty: u32,
    len: u32,
}

#[repr(C)]
struct InoLookupArgs {
    treeid: u64,
    objectid: u64,
    name: [u8; 4080],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SpaceInfoEntry {
    flags: u64,
    total_bytes: u64,
    used_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SpaceArgsHeader {
    space_slots: u64,
    total_spaces: u64,
}

#[repr(C)]
struct FsInfoArgs {
    max_id: u64,
    num_devices: u64,
    fsid: [u8; 16],
    nodesize: u32,
    sectorsize: u32,
    clone_alignment: u32,
    csum_type: u16,
    csum_size: u16,
    flags: u64,
    generation: u64,
    metadata_uuid: [u8; 16],
    reserved: [u8; 944],
}

#[repr(C)]
struct DevInfoArgs {
    devid: u64,
    uuid: [u8; 16],
    bytes_used: u64,
    total_bytes: u64,
    fsid: [u8; 16],
    unused: [u64; 377],
    path: [u8; 1024],
}

#[repr(C)]
struct LogicalInoArgs {
    logical: u64,
    size: u64,
    reserved: [u64; 3],
    flags: u64,
    inodes: u64,
}

#[repr(C)]
struct DataContainerHeader {
    bytes_left: u32,
    bytes_missing: u32,
    elem_cnt: u32,
    elem_missed: u32,
}

const BTRFS_IOC_TREE_SEARCH_V2: u64 =
    ioc(IOC_RW, BTRFS_IOCTL_MAGIC, 17, size_of::<SearchArgsV2Header>());
const BTRFS_IOC_INO_LOOKUP: u64 =
    ioc(IOC_RW, BTRFS_IOCTL_MAGIC, 18, size_of::<InoLookupArgs>());
const BTRFS_IOC_SPACE_INFO: u64 =
    ioc(IOC_RW, BTRFS_IOCTL_MAGIC, 20, size_of::<SpaceArgsHeader>());
const BTRFS_IOC_DEV_INFO: u64 =
    ioc(IOC_RW, BTRFS_IOCTL_MAGIC, 30, size_of::<DevInfoArgs>());
const BTRFS_IOC_FS_INFO: u64 =
    ioc(IOC_READ, BTRFS_IOCTL_MAGIC, 31, size_of::<FsInfoArgs>());
const BTRFS_IOC_LOGICAL_INO_V2: u64 =
    ioc(IOC_RW, BTRFS_IOCTL_MAGIC, 59, size_of::<LogicalInoArgs>());

unsafe extern "C" {
    fn ioctl(fd: i32, request: u64, ...) -> i32;
}

fn main() {
    if let Err(e) = run() {
        eprintln!("btrfs-ro-proxyd: {e}");
        std::process::exit(1);
    }
}

fn run() -> io::Result<()> {
    let mut mount_path = PathBuf::from("/");
    let mut socket_path = PathBuf::from(DEFAULT_SOCKET);
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-m" | "--mount" => {
                mount_path = PathBuf::from(args.next().unwrap_or_else(|| "/".to_string()));
            }
            "-s" | "--socket" => {
                socket_path =
                    PathBuf::from(args.next().unwrap_or_else(|| DEFAULT_SOCKET.to_string()));
            }
            "-h" | "--help" => {
                println!(
                    "btrfs-ro-proxyd [--mount /] [--socket /run/flock-disk/btrfs-ro.sock]"
                );
                return Ok(());
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unknown option: {other}"),
                ));
            }
        }
    }

    let _probe = File::open(&mount_path)?;

    if let Some(parent) = socket_path.parent() {
        fs::create_dir_all(parent)?;
    }
    if socket_path.exists() {
        let _ = fs::remove_file(&socket_path);
    }

    let listener = UnixListener::bind(&socket_path)?;
    fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o660))?;
    eprintln!(
        "btrfs-ro-proxyd: listening on {} (mount={})",
        socket_path.display(),
        mount_path.display()
    );

    let mount_arc = Arc::new(mount_path);
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let m = mount_arc.clone();
                thread::spawn(move || {
                    if let Err(e) = handle_conn(stream, &m)
                        && e.kind() != io::ErrorKind::UnexpectedEof
                        && e.kind() != io::ErrorKind::BrokenPipe
                    {
                        eprintln!("btrfs-ro-proxyd: client error: {e}");
                    }
                });
            }
            Err(e) => eprintln!("btrfs-ro-proxyd: accept error: {e}"),
        }
    }
    Ok(())
}

struct SearchBuf {
    raw: Vec<u64>,
    buf_bytes: usize,
}

impl SearchBuf {
    fn new(buf_bytes: usize) -> Self {
        let header_u64s = size_of::<SearchArgsV2Header>() / 8;
        let payload_u64s = buf_bytes.div_ceil(8);
        Self {
            raw: vec![0u64; header_u64s + payload_u64s],
            buf_bytes: payload_u64s * 8,
        }
    }

    fn exec_once(&mut self, fd: i32, key: SearchKey) -> io::Result<u32> {
        let header_bytes = size_of::<SearchArgsV2Header>();
        loop {
            let hdr_ptr = self.raw.as_mut_ptr() as *mut SearchArgsV2Header;
            unsafe {
                (*hdr_ptr).key = key;
                (*hdr_ptr).buf_size = self.buf_bytes as u64;
            }
            let ret = unsafe { ioctl(fd, BTRFS_IOC_TREE_SEARCH_V2, hdr_ptr) };
            if ret < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(75) {
                    let needed = unsafe { (*hdr_ptr).buf_size as usize };
                    let new_bytes = needed.max(self.buf_bytes * 2);
                    let header_u64s = header_bytes / 8;
                    let payload_u64s = new_bytes.div_ceil(8);
                    self.raw.resize(header_u64s + payload_u64s, 0);
                    self.buf_bytes = payload_u64s * 8;
                    continue;
                }
                return Err(err);
            }
            return Ok(unsafe { (*hdr_ptr).key.nr_items });
        }
    }

    fn payload(&self) -> &[u8] {
        let header_bytes = size_of::<SearchArgsV2Header>();
        unsafe {
            std::slice::from_raw_parts(
                (self.raw.as_ptr() as *const u8).add(header_bytes),
                self.buf_bytes,
            )
        }
    }
}

fn handle_conn(mut stream: UnixStream, mount_path: &Path) -> io::Result<()> {
    let fs_file = File::open(mount_path)?;
    let fd = fs_file.as_raw_fd();
    let mut sbuf: Option<SearchBuf> = None;
    let mut out_chunk: Vec<u8> = Vec::new();

    loop {
        let req: ProxyRequest = match read_frame(&mut stream) {
            Ok(r) => r,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(e) => return Err(e),
        };

        match req {
            ProxyRequest::Health => {
                let resp = match read_health(&fs_file, mount_path) {
                    Ok(h) => ProxyResponse::Health(h),
                    Err(e) => ProxyResponse::Error(e.to_string()),
                };
                write_frame(&mut stream, &resp)?;
                stream.flush()?;
            }
            ProxyRequest::InoLookup { tree_id, objectid } => {
                let resp = match ino_lookup(fd, tree_id, objectid) {
                    Ok(p) => ProxyResponse::InoLookup(p),
                    Err(e) => ProxyResponse::Error(e.to_string()),
                };
                write_frame(&mut stream, &resp)?;
                stream.flush()?;
            }
            ProxyRequest::TreeSearchStream {
                tree_id,
                min_objectid,
                max_objectid,
                min_transid,
                mut types,
            } => {
                types.sort_unstable();
                types.dedup();
                let buf = sbuf.get_or_insert_with(|| SearchBuf::new(SEARCH_BUF_BYTES));
                out_chunk.clear();
                match stream_tree_search(
                    fd,
                    buf,
                    &mut stream,
                    &mut out_chunk,
                    tree_id,
                    min_objectid,
                    max_objectid,
                    min_transid,
                    &types,
                ) {
                    Ok(()) => {
                        write_frame(&mut stream, &ProxyResponse::SearchDone)?;
                    }
                    Err(e) => {
                        write_frame(&mut stream, &ProxyResponse::Error(e.to_string()))?;
                    }
                }
                stream.flush()?;
            }
            ProxyRequest::ProbeMaxObjectid { tree_id } => {
                let mut tiny = SearchBuf::new(4096);
                let resp = match probe_max_objectid(fd, &mut tiny, tree_id) {
                    Ok(m) => ProxyResponse::MaxObjectid(m),
                    Err(e) => ProxyResponse::Error(e.to_string()),
                };
                write_frame(&mut stream, &resp)?;
                stream.flush()?;
            }
            ProxyRequest::LogicalInoV2 {
                logical,
                ignore_offset,
            } => {
                let resp = match logical_ino_v2(fd, logical, ignore_offset) {
                    Ok(v) => ProxyResponse::LogicalIno(v),
                    Err(e) => ProxyResponse::Error(e.to_string()),
                };
                write_frame(&mut stream, &resp)?;
                stream.flush()?;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_tree_search(
    fd: i32,
    buf: &mut SearchBuf,
    stream: &mut UnixStream,
    out_chunk: &mut Vec<u8>,
    tree_id: u64,
    min_obj: u64,
    max_obj: u64,
    min_transid: u64,
    types: &[u32],
) -> io::Result<()> {
    if types.is_empty() || min_obj > max_obj {
        return Ok(());
    }
    let orig_min_type = types[0];
    let max_type = *types.last().unwrap();
    let mut type_mask = [0u64; 4];
    for &ty in types {
        if ty < 256 {
            type_mask[(ty / 64) as usize] |= 1u64 << (ty % 64);
        }
    }

    const FLUSH_THRESHOLD: usize = 512 * 1024;
    let mut cur_min_obj = min_obj;

    while cur_min_obj <= max_obj {
        let key = SearchKey {
            tree_id,
            min_objectid: cur_min_obj,
            max_objectid: max_obj,
            min_offset: 0,
            max_offset: u64::MAX,
            min_transid,
            max_transid: u64::MAX,
            min_type: orig_min_type,
            max_type,
            nr_items: u32::MAX,
            ..Default::default()
        };
        let nr_items = buf.exec_once(fd, key)?;
        if nr_items == 0 {
            break;
        }

        let last_hdr = pack_matching_items(buf.payload(), nr_items, &type_mask, out_chunk);
        if out_chunk.len() >= FLUSH_THRESHOLD {
            flush_chunk(stream, out_chunk)?;
        }

        if last_hdr.offset < u64::MAX && type_in_mask(&type_mask, last_hdr.ty) {
            drain_single_type(
                fd,
                buf,
                stream,
                out_chunk,
                tree_id,
                last_hdr.objectid,
                last_hdr.ty,
                last_hdr.offset + 1,
                min_transid,
                FLUSH_THRESHOLD,
            )?;
        }
        for &ty in types {
            if ty > last_hdr.ty {
                drain_single_type(
                    fd,
                    buf,
                    stream,
                    out_chunk,
                    tree_id,
                    last_hdr.objectid,
                    ty,
                    0,
                    min_transid,
                    FLUSH_THRESHOLD,
                )?;
            }
        }

        if last_hdr.objectid == u64::MAX {
            break;
        }
        cur_min_obj = last_hdr.objectid + 1;
    }

    if !out_chunk.is_empty() {
        flush_chunk(stream, out_chunk)?;
    }
    Ok(())
}

#[inline]
fn type_in_mask(mask: &[u64; 4], ty: u32) -> bool {
    ty < 256 && (mask[(ty / 64) as usize] & (1u64 << (ty % 64))) != 0
}

#[allow(clippy::too_many_arguments)]
fn drain_single_type(
    fd: i32,
    buf: &mut SearchBuf,
    stream: &mut UnixStream,
    out_chunk: &mut Vec<u8>,
    tree_id: u64,
    objectid: u64,
    ty: u32,
    mut min_offset: u64,
    min_transid: u64,
    flush_threshold: usize,
) -> io::Result<()> {
    let mut single_mask = [0u64; 4];
    if ty < 256 {
        single_mask[(ty / 64) as usize] = 1u64 << (ty % 64);
    }
    loop {
        let key = SearchKey {
            tree_id,
            min_objectid: objectid,
            max_objectid: objectid,
            min_offset,
            max_offset: u64::MAX,
            min_transid,
            max_transid: u64::MAX,
            min_type: ty,
            max_type: ty,
            nr_items: u32::MAX,
            ..Default::default()
        };
        let nr_items = buf.exec_once(fd, key)?;
        if nr_items == 0 {
            break;
        }
        let last_hdr = pack_matching_items(buf.payload(), nr_items, &single_mask, out_chunk);
        if out_chunk.len() >= flush_threshold {
            flush_chunk(stream, out_chunk)?;
        }
        if last_hdr.offset == u64::MAX {
            break;
        }
        min_offset = last_hdr.offset + 1;
    }
    Ok(())
}

fn pack_matching_items(
    payload: &[u8],
    nr_items: u32,
    type_mask: &[u64; 4],
    out: &mut Vec<u8>,
) -> SearchHeader {
    let hdr_sz = size_of::<SearchHeader>();
    let mut off = 0usize;
    let mut last_hdr = SearchHeader::default();
    for _ in 0..nr_items {
        if off + hdr_sz > payload.len() {
            break;
        }
        let sh = unsafe { std::ptr::read_unaligned(payload.as_ptr().add(off) as *const SearchHeader) };
        let item_end = off + hdr_sz + sh.len as usize;
        if item_end > payload.len() {
            break;
        }
        if type_in_mask(type_mask, sh.ty) {
            out.extend_from_slice(&payload[off..item_end]);
        }
        off = item_end;
        last_hdr = sh;
    }
    last_hdr
}

fn flush_chunk(stream: &mut UnixStream, out_chunk: &mut Vec<u8>) -> io::Result<()> {
    let chunk = std::mem::take(out_chunk);
    write_frame(stream, &ProxyResponse::SearchChunk(chunk))
}

fn probe_max_objectid(fd: i32, buf: &mut SearchBuf, tree_id: u64) -> io::Result<u64> {
    let has_ge = |buf: &mut SearchBuf, min_obj: u64| -> io::Result<Option<u64>> {
        let key = SearchKey {
            tree_id,
            min_objectid: min_obj,
            max_objectid: BTRFS_LAST_FREE_OBJECTID,
            min_offset: 0,
            max_offset: u64::MAX,
            min_transid: 0,
            max_transid: u64::MAX,
            min_type: 0,
            max_type: 255,
            nr_items: 1,
            ..Default::default()
        };
        let n = buf.exec_once(fd, key)?;
        if n == 0 {
            return Ok(None);
        }
        let sh = unsafe { std::ptr::read_unaligned(buf.payload().as_ptr() as *const SearchHeader) };
        Ok(Some(sh.objectid))
    };

    let Some(first) = has_ge(buf, BTRFS_FIRST_FREE_OBJECTID)? else {
        return Ok(BTRFS_FIRST_FREE_OBJECTID);
    };
    let mut lo = first;
    let mut step = 1024u64;
    let mut hi;

    loop {
        let cand = lo.saturating_add(step).min(BTRFS_LAST_FREE_OBJECTID);
        if let Some(found) = has_ge(buf, cand)? {
            lo = found;
            if cand >= BTRFS_LAST_FREE_OBJECTID || step >= (1u64 << 60) {
                hi = BTRFS_LAST_FREE_OBJECTID;
                break;
            }
            step = step.saturating_mul(4);
        } else {
            hi = cand;
            break;
        }
    }

    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if let Some(found) = has_ge(buf, mid)? {
            lo = found;
        } else {
            hi = mid;
        }
    }
    Ok(lo)
}

fn ino_lookup(fd: i32, treeid: u64, objectid: u64) -> io::Result<String> {
    let mut args = InoLookupArgs {
        treeid,
        objectid,
        name: [0u8; 4080],
    };
    let ret = unsafe { ioctl(fd, BTRFS_IOC_INO_LOOKUP, &mut args) };
    if ret < 0 {
        return Err(io::Error::last_os_error());
    }
    let nul = args.name.iter().position(|&b| b == 0).unwrap_or(args.name.len());
    let s = String::from_utf8_lossy(&args.name[..nul]);
    Ok(s.trim_end_matches('/').to_string())
}

fn logical_ino_v2(fd: i32, logical: u64, ignore_offset: bool) -> io::Result<Vec<(u64, u64, u64)>> {
    let mut bufsize: usize = 4096;
    loop {
        let mut raw = vec![0u64; bufsize.div_ceil(8)];
        let mut args = LogicalInoArgs {
            logical,
            size: (raw.len() * 8) as u64,
            reserved: [0; 3],
            flags: if ignore_offset {
                BTRFS_LOGICAL_INO_ARGS_IGNORE_OFFSET
            } else {
                0
            },
            inodes: raw.as_mut_ptr() as u64,
        };
        let ret = unsafe { ioctl(fd, BTRFS_IOC_LOGICAL_INO_V2, &mut args) };
        if ret < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(2) {
                return Ok(Vec::new());
            }
            return Err(err);
        }
        let hdr = unsafe { std::ptr::read_unaligned(raw.as_ptr() as *const DataContainerHeader) };
        if hdr.bytes_missing == 0 || bufsize >= 16 * 1024 * 1024 {
            let elem_cnt = hdr.elem_cnt as usize;
            let vals = &raw[2..];
            let triples = (elem_cnt / 3).min(vals.len() / 3);
            let mut out = Vec::with_capacity(triples);
            for i in 0..triples {
                out.push((vals[i * 3], vals[i * 3 + 1], vals[i * 3 + 2]));
            }
            return Ok(out);
        }
        bufsize = (bufsize + hdr.bytes_missing as usize).min(16 * 1024 * 1024);
    }
}

fn read_health(fs_file: &File, mount_path: &Path) -> io::Result<FsHealthDto> {
    let fd = fs_file.as_raw_fd();
    let mut fi: FsInfoArgs = unsafe { std::mem::zeroed() };
    if unsafe { ioctl(fd, BTRFS_IOC_FS_INFO, &mut fi) } < 0 {
        return Err(io::Error::last_os_error());
    }

    let mut device_size = 0u64;
    let mut device_allocated = 0u64;
    for devid in 1..=fi.max_id {
        let mut di: DevInfoArgs = unsafe { std::mem::zeroed() };
        di.devid = devid;
        let ret = unsafe { ioctl(fd, BTRFS_IOC_DEV_INFO, &mut di) };
        if ret < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(19) {
                continue;
            }
            return Err(err);
        }
        device_size += di.total_bytes;
        device_allocated += di.bytes_used;
    }

    let mut probe = SpaceArgsHeader::default();
    if unsafe { ioctl(fd, BTRFS_IOC_SPACE_INFO, &mut probe) } < 0 {
        return Err(io::Error::last_os_error());
    }
    let count = probe.total_spaces as usize;
    let mut h = FsHealthDto {
        fsid: fi.fsid,
        device_size,
        device_allocated,
        device_unallocated: device_size.saturating_sub(device_allocated),
        metadata_ratio: 1,
        ..Default::default()
    };

    if count > 0 {
        let hdr_bytes = size_of::<SpaceArgsHeader>();
        let total_bytes = hdr_bytes + count * size_of::<SpaceInfoEntry>();
        let mut buf = vec![0u64; total_bytes.div_ceil(8)];
        let ptr = buf.as_mut_ptr() as *mut SpaceArgsHeader;
        unsafe {
            (*ptr).space_slots = count as u64;
            (*ptr).total_spaces = 0;
        }
        if unsafe { ioctl(fd, BTRFS_IOC_SPACE_INFO, ptr) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let got = unsafe { (*ptr).total_spaces as usize }.min(count);
        let entries_ptr =
            unsafe { (buf.as_ptr() as *const u8).add(hdr_bytes) as *const SpaceInfoEntry };
        for sp in unsafe { std::slice::from_raw_parts(entries_ptr, got) } {
            if sp.flags & BTRFS_SPACE_INFO_GLOBAL_RSV != 0 {
                h.global_reserve_total += sp.total_bytes;
                h.global_reserve_used += sp.used_bytes;
            } else if sp.flags & BTRFS_BLOCK_GROUP_DATA != 0 {
                h.data_total += sp.total_bytes;
                h.data_used += sp.used_bytes;
            } else if sp.flags & BTRFS_BLOCK_GROUP_METADATA != 0 {
                h.metadata_total += sp.total_bytes;
                h.metadata_used += sp.used_bytes;
                if sp.flags & (BTRFS_BLOCK_GROUP_DUP | BTRFS_BLOCK_GROUP_RAID1 | BTRFS_BLOCK_GROUP_RAID10) != 0 {
                    h.metadata_ratio = 2;
                } else if sp.flags & BTRFS_BLOCK_GROUP_RAID1C3 != 0 {
                    h.metadata_ratio = 3;
                } else if sp.flags & BTRFS_BLOCK_GROUP_RAID1C4 != 0 {
                    h.metadata_ratio = 4;
                }
            } else if sp.flags & BTRFS_BLOCK_GROUP_SYSTEM != 0 {
                h.system_total += sp.total_bytes;
                h.system_used += sp.used_bytes;
            }
        }
    }

    h.statfs_avail = statvfs_avail(mount_path).unwrap_or(0);
    Ok(h)
}

fn statvfs_avail(path: &Path) -> io::Result<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    #[repr(C)]
    struct StatVfs {
        f_bsize: u64,
        f_frsize: u64,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_favail: u64,
        f_fsid: u64,
        f_flag: u64,
        f_namemax: u64,
        __f_spare: [i32; 6],
    }
    unsafe extern "C" {
        fn statvfs(path: *const i8, buf: *mut StatVfs) -> i32;
    }

    let cpath = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in path"))?;
    let mut st: StatVfs = unsafe { std::mem::zeroed() };
    if unsafe { statvfs(cpath.as_ptr(), &mut st) } < 0 {
        return Err(io::Error::last_os_error());
    }
    let fr = if st.f_frsize != 0 { st.f_frsize } else { st.f_bsize };
    Ok(st.f_bavail.saturating_mul(fr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uapi_struct_sizes_match_linux_6_18() {
        assert_eq!(size_of::<SearchKey>(), 104);
        assert_eq!(size_of::<SearchArgsV2Header>(), 112);
        assert_eq!(size_of::<SearchHeader>(), 32);
        assert_eq!(size_of::<InoLookupArgs>(), 4096);
        assert_eq!(size_of::<SpaceArgsHeader>(), 16);
        assert_eq!(size_of::<SpaceInfoEntry>(), 24);
        assert_eq!(size_of::<FsInfoArgs>(), 1024);
        assert_eq!(size_of::<DevInfoArgs>(), 4096);
        assert_eq!(size_of::<LogicalInoArgs>(), 56);
    }

    #[test]
    fn postcard_roundtrip() {
        let req = ProxyRequest::TreeSearchStream {
            tree_id: 257,
            min_objectid: 256,
            max_objectid: 99999,
            min_transid: 12345,
            types: vec![1, 96, 108],
        };
        let bytes = postcard::to_allocvec(&req).unwrap();
        let back: ProxyRequest = postcard::from_bytes(&bytes).unwrap();
        match back {
            ProxyRequest::TreeSearchStream { tree_id, types, .. } => {
                assert_eq!(tree_id, 257);
                assert_eq!(types, vec![1, 96, 108]);
            }
            _ => panic!("wrong variant"),
        }
    }
}
