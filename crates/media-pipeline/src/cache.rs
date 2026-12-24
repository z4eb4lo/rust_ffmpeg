//! Per-process metadata cache. Key: path + size + mtime_ns (legacy
//! media._count uses the same triple). One ffprobe per file per run.

use media_core::{error::MediaResult, metadata::VideoMetadata};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    path: PathBuf,
    size: u64,
    mtime_ns: u64,
}

pub struct MetadataCache {
    map: HashMap<CacheKey, MediaResult<VideoMetadata>>,
}

fn stat_key(path: &str) -> MediaResult<CacheKey> {
    let meta = std::fs::metadata(path)
        .map_err(|e| media_core::error::MediaError::FileNotFound(format!("{path}: {e}")))?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    Ok(CacheKey {
        path: Path::new(path).to_path_buf(),
        size: meta.len(),
        mtime_ns,
    })
}

impl MetadataCache {
    pub fn new() -> Self {
        Self { map: HashMap::new() }
    }

    /// Returns cached metadata or probes and caches the result (including
    /// errors, so a failing file is not re-probed within the same stat).
    pub fn get(&mut self, path: &str) -> MediaResult<VideoMetadata> {
        let key = stat_key(path)?;
        if let Some(hit) = self.map.get(&key) {
            return hit.clone();
        }
        let res = media_decode::probe_ffprobe(path);
        self.map.insert(key, res.clone());
        res
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }
}

impl Default for MetadataCache {
    fn default() -> Self {
        Self::new()
    }
}

// MediaError is Clone (all payloads are owned strings/values).

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_hits_on_same_stat() {
        let mut c = MetadataCache::new();
        let path = r"bench/videos/50cda54c6dada90e.mp4";
        let m1 = c.get(path).expect("probe1");
        let m2 = c.get(path).expect("probe2");
        assert_eq!(m1, m2);
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn missing_file_errors() {
        let mut c = MetadataCache::new();
        let r = c.get(r"/tmp/nonexistent.mp4");
        assert!(matches!(r, Err(media_core::error::MediaError::FileNotFound(_))));
    }
}
