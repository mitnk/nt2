//! Reader for the weight files, `FV51MAC1` and `FEAG3M01`: 8-byte magic, `u64` header length, JSON header, then raw
//! little-endian tensors at absolute, 64-byte aligned offsets.

use std::{collections::HashMap, fs::File, ops::Deref, path::Path};

use anyhow::{Context, Result, bail, ensure};
use half::f16;
use memmap2::Mmap;
use serde::Deserialize;

use crate::config::Config;

const MAGIC: &[u8; 8] = b"FV51MAC1";

/// Location and type of one tensor in the file.
#[derive(Debug, Clone, Deserialize)]
pub struct Entry {
    pub name: String,
    pub offset: usize,
    pub nbytes: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct Header {
    format: String,
    config: serde_json::Value,
    head_meta: Option<HeadMeta>,
    entries: Vec<Entry>,
}

/// Row counts of the four LM-head tiers, in head row order: NF4, NF3, trellis, fp16.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct HeadMeta {
    pub n4: usize,
    pub n3: usize,
    pub nt: usize,
    pub n0: usize,
}

/// Tensors of a memory-mapped weights file.
#[derive(Debug)]
pub struct Tensors {
    map: Mmap,
    entries: HashMap<String, Entry>,
}

/// Weights of the main model.
#[derive(Debug)]
pub struct Container {
    tensors: Tensors,
    pub config: Config,
    pub head_meta: HeadMeta,
}

impl Deref for Container {
    type Target = Tensors;

    fn deref(&self) -> &Tensors {
        &self.tensors
    }
}

/// Plain-old-data element types stored in the container.
///
/// # Safety
/// Implementors must accept every bit pattern and match the named dtype's layout.
pub unsafe trait Element: Copy {
    const DTYPE: &'static str;
}
// SAFETY: all of these are valid for any bit pattern and little-endian on Apple silicon.
unsafe impl Element for u8 {
    const DTYPE: &'static str = "|u1";
}
unsafe impl Element for u32 {
    const DTYPE: &'static str = "<u4";
}
unsafe impl Element for i32 {
    const DTYPE: &'static str = "<i4";
}
unsafe impl Element for f16 {
    const DTYPE: &'static str = "<f2";
}
unsafe impl Element for f32 {
    const DTYPE: &'static str = "<f4";
}

impl Container {
    pub fn open(path: &Path) -> Result<Self> {
        let (tensors, config, head_meta) = Tensors::open(path, MAGIC, "fermion_v51_mac_v1")?;
        let config = Config::from_header(&config)?;
        Ok(Self { tensors, config, head_meta: head_meta.context("missing head_meta")? })
    }
}

impl Tensors {
    /// Maps a file and returns its tensors and the configuration parts of its header.
    pub fn open(
        path: &Path,
        magic: &[u8; 8],
        format: &str,
    ) -> Result<(Self, serde_json::Value, Option<HeadMeta>)> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        // SAFETY: the file is mapped read-only and treated as immutable while the process runs.
        let map = unsafe { Mmap::map(&file)? };
        ensure!(
            map.len() >= 16 && &map[..8] == magic,
            "{} is not a {} file",
            path.display(),
            String::from_utf8_lossy(magic)
        );
        let header_len = u64::from_le_bytes(map[8..16].try_into()?) as usize;
        let header_end = 16usize.checked_add(header_len).filter(|&end| end <= map.len());
        let Some(header_end) = header_end else { bail!("truncated header") };
        let header: Header = serde_json::from_slice(&map[16..header_end]).context("bad header")?;
        ensure!(header.format == format, "unsupported format {}", header.format);
        let mut entries = HashMap::with_capacity(header.entries.len());
        for entry in header.entries {
            let end = entry.offset.checked_add(entry.nbytes);
            ensure!(end.is_some_and(|end| end <= map.len()), "tensor {} is truncated", entry.name);
            entries.insert(entry.name.clone(), entry);
        }
        Ok((Self { map, entries }, header.config, header.head_meta))
    }

    pub fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries.get(name).with_context(|| format!("missing tensor {name}"))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.entries.values()
    }

    /// The whole mapped file.
    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    /// Typed view of a tensor, checked against its dtype and expected element count.
    pub fn tensor<T: Element>(&self, name: &str, len: usize) -> Result<&[T]> {
        let entry = self.entry(name)?;
        ensure!(entry.dtype == T::DTYPE, "{name}: dtype {} != {}", entry.dtype, T::DTYPE);
        ensure!(
            entry.nbytes == len * size_of::<T>(),
            "{name}: {} bytes, expected {len} x {}",
            entry.nbytes,
            size_of::<T>()
        );
        let bytes = &self.map[entry.offset..entry.offset + entry.nbytes];
        ensure!(bytes.as_ptr().cast::<T>().is_aligned(), "{name}: misaligned");
        // SAFETY: length, alignment and dtype were checked above; `T: Element` accepts any bits.
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), len) })
    }
}
