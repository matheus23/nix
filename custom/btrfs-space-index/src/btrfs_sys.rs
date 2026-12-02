//! Linux Btrfs UAPI constants, unprivileged `FS_INFO` check, and packed B-tree item parsers.
//!
//! Verified against Linux 6.18 `<linux/btrfs.h>` and `<linux/btrfs_tree.h>`.
//! Privileged tree/ino/space ioctls live exclusively in `btrfs-ro-proxy`.

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io;
use std::mem::size_of;
use std::os::fd::AsRawFd;

const BTRFS_IOCTL_MAGIC: u64 = 0x94;
const IOC_NONE: u64 = 0;
const IOC_WRITE: u64 = 1;
const IOC_READ: u64 = 2;

const fn ioc(dir: u64, ty: u64, nr: u64, size: usize) -> u64 {
    (dir << 30) | ((size as u64) << 16) | (ty << 8) | nr
}

pub const BTRFS_ROOT_TREE_OBJECTID: u64 = 1;
pub const BTRFS_FS_TREE_OBJECTID: u64 = 5;
pub const BTRFS_FIRST_FREE_OBJECTID: u64 = 256;
pub const BTRFS_LAST_FREE_OBJECTID: u64 = u64::MAX - 255;

pub const BTRFS_INODE_ITEM_KEY: u32 = 1;
pub const BTRFS_DIR_INDEX_KEY: u32 = 96;
pub const BTRFS_EXTENT_DATA_KEY: u32 = 108;
pub const BTRFS_ROOT_ITEM_KEY: u32 = 132;
pub const BTRFS_ROOT_BACKREF_KEY: u32 = 144;

pub const BTRFS_FILE_EXTENT_INLINE: u8 = 0;
/// On-disk `ROOT_ITEM.flags` read-only bit (`<linux/btrfs_tree.h>`).
pub const BTRFS_ROOT_SUBVOL_RDONLY: u64 = 1 << 0;
/// Ioctl `BTRFS_IOC_SUBVOL_{GET,SET}FLAGS` read-only bit (`<linux/btrfs.h>`).
pub const BTRFS_SUBVOL_RDONLY: u64 = 1 << 1;

pub const S_IFMT: u32 = 0o170000;
pub const S_IFDIR: u32 = 0o040000;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct SearchHeader {
    pub transid: u64,
    pub objectid: u64,
    pub offset: u64,
    pub ty: u32,
    pub len: u32,
}

#[repr(C)]
pub struct FsInfoArgs {
    pub max_id: u64,
    pub num_devices: u64,
    pub fsid: [u8; 16],
    pub nodesize: u32,
    pub sectorsize: u32,
    pub clone_alignment: u32,
    pub csum_type: u16,
    pub csum_size: u16,
    pub flags: u64,
    pub generation: u64,
    pub metadata_uuid: [u8; 16],
    pub reserved: [u8; 944],
}

const BTRFS_IOC_SYNC: u64 = ioc(IOC_NONE, BTRFS_IOCTL_MAGIC, 8, 0);
const BTRFS_IOC_SUBVOL_GETFLAGS: u64 = ioc(IOC_READ, BTRFS_IOCTL_MAGIC, 25, size_of::<u64>());
const BTRFS_IOC_SUBVOL_SETFLAGS: u64 = ioc(IOC_WRITE, BTRFS_IOCTL_MAGIC, 26, size_of::<u64>());
const BTRFS_IOC_FS_INFO: u64 = ioc(IOC_READ, BTRFS_IOCTL_MAGIC, 31, size_of::<FsInfoArgs>());

unsafe extern "C" {
    fn ioctl(fd: i32, request: u64, ...) -> i32;
}

/// Unprivileged `BTRFS_IOC_FS_INFO` call used only to match `/proc/mounts` entries by `fsid`.
pub fn fs_info(file: &File) -> io::Result<FsInfoArgs> {
    let mut args: FsInfoArgs = unsafe { std::mem::zeroed() };
    let ret = unsafe { ioctl(file.as_raw_fd(), BTRFS_IOC_FS_INFO, &mut args) };
    if ret < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(args)
}

/// Read subvolume flags (`BTRFS_IOC_SUBVOL_GETFLAGS`, returns bitmask using `BTRFS_SUBVOL_RDONLY`).
pub fn subvol_getflags(file: &File) -> io::Result<u64> {
    let mut flags: u64 = 0;
    let ret = unsafe { ioctl(file.as_raw_fd(), BTRFS_IOC_SUBVOL_GETFLAGS, &mut flags) };
    if ret < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(flags)
}

/// Write subvolume flags (`BTRFS_IOC_SUBVOL_SETFLAGS`, requires `CAP_SYS_ADMIN` / root).
pub fn subvol_setflags(file: &File, flags: u64) -> io::Result<()> {
    let ret = unsafe { ioctl(file.as_raw_fd(), BTRFS_IOC_SUBVOL_SETFLAGS, &flags) };
    if ret < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Commit pending Btrfs transactions on the filesystem containing `file` (`BTRFS_IOC_SYNC`).
pub fn filesystem_sync(file: &File) -> io::Result<()> {
    let ret = unsafe { ioctl(file.as_raw_fd(), BTRFS_IOC_SYNC) };
    if ret < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FsHealth {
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

// ---------------------------------------------------------------------------
// Packed B-tree item parsers (little-endian on-disk format)
// ---------------------------------------------------------------------------

#[inline]
fn le_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}

#[inline]
fn le_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn le_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

#[derive(Debug, Clone)]
pub struct ParsedRootItem {
    pub generation: u64,
    pub flags: u64,
    pub refs: u32,
    pub uuid: [u8; 16],
    pub parent_uuid: [u8; 16],
    pub received_uuid: [u8; 16],
    pub ctransid: u64,
    pub otransid: u64,
    pub otime_sec: u64,
}

pub fn parse_root_item(data: &[u8]) -> Option<ParsedRootItem> {
    if data.len() < 239 {
        return None;
    }
    let generation = le_u64(data, 160);
    let flags = le_u64(data, 208);
    let refs = le_u32(data, 216);

    let (uuid, parent_uuid, received_uuid, ctransid, otransid, otime_sec) = if data.len() >= 375 {
        let gen_v2 = le_u64(data, 239);
        if gen_v2 == generation {
            let mut uuid = [0u8; 16];
            let mut parent_uuid = [0u8; 16];
            let mut received_uuid = [0u8; 16];
            uuid.copy_from_slice(&data[247..263]);
            parent_uuid.copy_from_slice(&data[263..279]);
            received_uuid.copy_from_slice(&data[279..295]);
            let ctransid = le_u64(data, 295);
            let otransid = le_u64(data, 303);
            let otime_sec = le_u64(data, 339);
            (uuid, parent_uuid, received_uuid, ctransid, otransid, otime_sec)
        } else {
            ([0; 16], [0; 16], [0; 16], generation, generation, 0)
        }
    } else {
        ([0; 16], [0; 16], [0; 16], generation, generation, 0)
    };

    Some(ParsedRootItem {
        generation,
        flags,
        refs,
        uuid,
        parent_uuid,
        received_uuid,
        ctransid,
        otransid,
        otime_sec,
    })
}

#[derive(Debug, Clone)]
pub struct ParsedRootBackref {
    pub dirid: u64,
    pub name: String,
}

pub fn parse_root_backref(data: &[u8]) -> Option<ParsedRootBackref> {
    if data.len() < 18 {
        return None;
    }
    let dirid = le_u64(data, 0);
    let name_len = le_u16(data, 16) as usize;
    if 18 + name_len > data.len() {
        return None;
    }
    let name = String::from_utf8_lossy(&data[18..18 + name_len]).into_owned();
    Some(ParsedRootBackref { dirid, name })
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct ParsedInodeItem {
    pub generation: u64,
    pub transid: u64,
    pub size: u64,
    pub nbytes: u64,
    pub mode: u32,
}

impl ParsedInodeItem {
    #[inline]
    pub fn is_dir(self) -> bool {
        (self.mode & S_IFMT) == S_IFDIR
    }
}

pub fn parse_inode_item(data: &[u8]) -> Option<ParsedInodeItem> {
    if data.len() < 56 {
        return None;
    }
    Some(ParsedInodeItem {
        generation: le_u64(data, 0),
        transid: le_u64(data, 8),
        size: le_u64(data, 16),
        nbytes: le_u64(data, 24),
        mode: le_u32(data, 52),
    })
}

/// Zero-allocation `BTRFS_DIR_INDEX_KEY` parser returning `(target_raw, raw_name_bytes)` where
/// bit 63 of `target_raw` is set for `NestedSubvol(root_id)` and clear for `Inode(child_inum)`.
#[inline]
pub fn parse_dir_item_raw(data: &[u8]) -> Option<(u64, &[u8])> {
    if data.len() < 30 {
        return None;
    }
    let loc_obj = le_u64(data, 0);
    let loc_ty = data[8];
    let name_len = le_u16(data, 27) as usize;
    if 30 + name_len > data.len() {
        return None;
    }
    let target_raw = if loc_ty == BTRFS_ROOT_ITEM_KEY as u8 {
        loc_obj | (1u64 << 63)
    } else if loc_ty == BTRFS_INODE_ITEM_KEY as u8 {
        loc_obj
    } else {
        return None;
    };
    Some((target_raw, &data[30..30 + name_len]))
}

#[derive(Debug, Clone, Copy)]
pub struct ParsedFileExtent {
    pub ty: u8,
    pub ram_bytes: u64,
    pub disk_bytenr: u64,
    pub disk_num_bytes: u64,
    pub num_bytes: u64,
}

pub fn parse_file_extent(data: &[u8]) -> Option<ParsedFileExtent> {
    if data.len() < 21 {
        return None;
    }
    let ram_bytes = le_u64(data, 8);
    let ty = data[20];
    if ty == BTRFS_FILE_EXTENT_INLINE {
        return Some(ParsedFileExtent {
            ty,
            ram_bytes,
            disk_bytenr: 0,
            disk_num_bytes: 0,
            num_bytes: ram_bytes,
        });
    }
    if data.len() < 53 {
        return None;
    }
    Some(ParsedFileExtent {
        ty,
        ram_bytes,
        disk_bytenr: le_u64(data, 21),
        disk_num_bytes: le_u64(data, 29),
        num_bytes: le_u64(data, 45),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uapi_struct_sizes_match_linux_6_18() {
        assert_eq!(size_of::<SearchHeader>(), 32);
        assert_eq!(size_of::<FsInfoArgs>(), 1024);
        assert_eq!(BTRFS_IOC_SYNC, 0x9408);
        assert_eq!(BTRFS_IOC_SUBVOL_GETFLAGS, 0x8008_9419);
        assert_eq!(BTRFS_IOC_SUBVOL_SETFLAGS, 0x4008_941a);
    }
}
