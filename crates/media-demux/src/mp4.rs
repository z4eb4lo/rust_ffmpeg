//! MP4 box walker + sample table. Decode-order access units for H.264.

use media_core::error::{MediaError, MediaResult};
use std::fs::File;
use std::io::Read;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecId {
    Avc1,
    Hvc1,
    Hev1,
    Mp4a,
    Other,
}

#[derive(Debug, Clone)]
pub struct TrackInfo {
    pub handler: u32, // 'vide' etc.
    pub codec: CodecId,
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub duration: u64,
    pub config: Vec<u8>, // avcC/hvcC payload after the 8-byte box header
}

#[derive(Debug, Clone, Copy)]
pub struct Sample {
    pub offset: u64,
    pub size: u32,
    pub is_sync: bool,
    pub decode_index: u64,
    /// Presentation timestamp in track timescale: stts decode time plus ctts
    /// composition offset minus the first elst media_time.
    pub pts: i64,
}

pub struct Mp4File {
    data: Vec<u8>,
}

fn u32be(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

impl Mp4File {
    pub fn open(path: &str) -> MediaResult<Self> {
        let mut f =
            File::open(path).map_err(|e| MediaError::FileNotFound(format!("{path}: {e}")))?;
        let mut data = Vec::new();
        f.read_to_end(&mut data)
            .map_err(|e| MediaError::InternalError(format!("read: {e}")))?;
        Ok(Self { data })
    }

    /// Whole file contents; sample offsets index into it.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Walk top-level boxes, find moov, return first video track + samples.
    pub fn first_video_track(&self) -> MediaResult<(TrackInfo, Vec<Sample>)> {
        let mut cursor = 0usize;
        while cursor + 8 <= self.data.len() {
            let (typ, body, next) = self.box_at(cursor)?;
            match typ {
                t if &t == b"moov" => {
                    return self.walk_moov(body);
                }
                _ => cursor = next,
            }
        }
        Err(MediaError::InvalidMetadata("no moov box".into()))
    }

    fn box_at(&self, off: usize) -> MediaResult<([u8; 4], &[u8], usize)> {
        if off + 8 > self.data.len() {
            return Err(MediaError::InvalidMetadata("truncated box".into()));
        }
        let size32 = u32be(&self.data, off) as u64;
        let typ = [
            self.data[off + 4],
            self.data[off + 5],
            self.data[off + 6],
            self.data[off + 7],
        ];
        let (hdr, size) = if size32 == 1 {
            if off + 16 > self.data.len() {
                return Err(MediaError::InvalidMetadata("truncated largesize".into()));
            }
            let big = u64::from_be_bytes(self.data[off + 8..off + 16].try_into().unwrap());
            (16usize, big)
        } else {
            (8usize, size32)
        };
        let end = off + size as usize;
        if end > self.data.len() || size < hdr as u64 {
            return Err(MediaError::InvalidMetadata("box size out of range".into()));
        }
        Ok((typ, &self.data[off + hdr..end], end))
    }

    fn find<'a>(&self, body: &'a [u8], typ: &[u8; 4]) -> MediaResult<&'a [u8]> {
        let mut cursor = 0usize;
        while cursor + 8 <= body.len() {
            let (t, b, next) = self.box_at_rel(body, cursor)?;
            if &t == typ {
                return Ok(b);
            }
            cursor = next;
        }
        Err(MediaError::InvalidMetadata(format!(
            "box {typ:?} not found"
        )))
    }

    fn box_at_rel<'a>(
        &self,
        body: &'a [u8],
        off: usize,
    ) -> MediaResult<([u8; 4], &'a [u8], usize)> {
        // Same as box_at but within a slice; sizes are relative to off.
        if off + 8 > body.len() {
            return Err(MediaError::InvalidMetadata("truncated box".into()));
        }
        let size32 = u32be(body, off) as u64;
        let typ = [body[off + 4], body[off + 5], body[off + 6], body[off + 7]];
        let (hdr, size) = if size32 == 1 {
            let big = u64::from_be_bytes(body[off + 8..off + 16].try_into().unwrap());
            (16usize, big)
        } else {
            (8usize, size32)
        };
        let end = off + size as usize;
        if end > body.len() || size < hdr as u64 {
            return Err(MediaError::InvalidMetadata("box size out of range".into()));
        }
        Ok((typ, &body[off + hdr..end], end))
    }

    fn walk_moov(&self, moov: &[u8]) -> MediaResult<(TrackInfo, Vec<Sample>)> {
        let mut cursor = 0usize;
        while cursor + 8 <= moov.len() {
            let (typ, body, next) = self.box_at_rel(moov, cursor)?;
            if &typ == b"trak" {
                if let Ok(res) = self.walk_trak(body) {
                    return Ok(res);
                }
            }
            cursor = next;
        }
        Err(MediaError::InvalidMetadata("no trak".into()))
    }

    fn walk_trak(&self, trak: &[u8]) -> MediaResult<(TrackInfo, Vec<Sample>)> {
        let mdia = self.find(trak, b"mdia")?;
        // hdlr
        let hdlr = self.find(mdia, b"hdlr")?;
        let handler = u32be(hdlr, 8); // FullBox: version/flags(4) + pre_defined(4) + handler_type
        if handler != u32::from_be_bytes(*b"vide") {
            return Err(MediaError::InvalidMetadata("not video".into()));
        }
        let minf = self.find(mdia, b"minf")?;
        let stbl = self.find(minf, b"stbl")?;
        let mdhd = self.find(mdia, b"mdhd")?;
        let (timescale, duration) = parse_mdhd(mdhd);
        // stsd: version(4) + entry_count(4) + first entry
        let stsd = self.find(stbl, b"stsd")?;
        let (codec, width, height, config) = parse_stsd(stsd)?;
        // Edit list: first entry's media_time shifts the presentation start.
        // FFmpeg's mov demuxer computes sample pts = stts_cumulative - media_time,
        // so samples before the edit start get negative pts and are dropped.
        let edit_media_time = self
            .find(trak, b"edts")
            .ok()
            .and_then(|edts| self.find(edts, b"elst").ok())
            .map(|elst| parse_elst_media_time(elst))
            .unwrap_or(0);
        let samples = self.collect_samples(stbl, edit_media_time)?;
        Ok((
            TrackInfo {
                handler,
                codec,
                width,
                height,
                timescale,
                duration,
                config,
            },
            samples,
        ))
    }

    fn collect_samples(&self, stbl: &[u8], edit_media_time: i64) -> MediaResult<Vec<Sample>> {
        let stts = self.find(stbl, b"stts")?;
        let stsc = self.find(stbl, b"stsc")?;
        let stsz = self.find(stbl, b"stsz")?;
        let stco = self.find(stbl, b"stco")?;
        // stts -> cumulative decode time (timescale units) per sample, before the
        // edit-list shift. stts: version/flags(4) entry_count(4) + (count,delta)*n.
        let stts_n = u32be(stts, 4) as usize;
        let mut pts_base: Vec<i64> = Vec::new();
        {
            let mut cum: i64 = 0;
            for i in 0..stts_n {
                let o = 8 + 8 * i;
                let cnt = u32be(stts, o) as usize;
                let delta = u32be(stts, o + 4) as i64;
                for _ in 0..cnt {
                    pts_base.push(cum);
                    cum += delta;
                }
            }
        }
        // stsz: version/flags(4) sample_size(4) sample_count(4) entries...
        let sample_size = u32be(stsz, 4);
        let count = u32be(stsz, 8);
        if pts_base.len() != count as usize {
            return Err(MediaError::InvalidMetadata(
                "stts/stsz sample count mismatch".into(),
            ));
        }
        if let Ok(ctts) = self.find(stbl, b"ctts") {
            apply_composition_offsets(&mut pts_base, ctts)?;
        }
        // FFmpeg presents the first visible frame of a non-empty video edit
        // at zero even if media_time falls between sample boundaries.
        // Preserve pre-roll timestamps relative to that same origin.
        let visible_origin = if edit_media_time > 0 {
            pts_base
                .iter()
                .copied()
                .filter(|&pts| pts >= edit_media_time)
                .min()
                .unwrap_or(edit_media_time)
        } else {
            edit_media_time
        };
        let sizes: Vec<u32> = if sample_size != 0 {
            vec![sample_size; count as usize]
        } else {
            let mut v = Vec::with_capacity(count as usize);
            for i in 0..count as usize {
                v.push(u32be(stsz, 12 + 4 * i));
            }
            v
        };
        // stco: version/flags(4) entry_count(4) offsets...
        let nchunks = u32be(stco, 4) as usize;
        let mut chunk_offsets = Vec::with_capacity(nchunks);
        for i in 0..nchunks {
            chunk_offsets.push(u64::from(u32be(stco, 8 + 4 * i)));
        }
        // stsc: version/flags(4) entry_count(4) entries(first_chunk, sppc, first_sample)
        let nstsc = u32be(stsc, 4) as usize;
        let mut sc: Vec<(u32, u32, u32)> = Vec::with_capacity(nstsc);
        for i in 0..nstsc {
            let o = 8 + 12 * i;
            sc.push((u32be(stsc, o), u32be(stsc, o + 4), u32be(stsc, o + 8)));
        }
        let mut samples: Vec<Sample> = Vec::with_capacity(sizes.len());
        let mut sample_idx = 0usize; // 1-based "first sample of chunk" cursor
        let mut sc_pos = 0usize;
        for chunk in 0..chunk_offsets.len() {
            // advance stsc pointer
            while sc_pos + 1 < sc.len() && chunk + 1 >= sc[sc_pos + 1].0 as usize {
                sc_pos += 1;
            }
            let sppc = sc[sc_pos].1 as usize;
            let mut off = chunk_offsets[chunk];
            for _ in 0..sppc {
                if sample_idx >= sizes.len() {
                    break;
                }
                samples.push(Sample {
                    offset: off,
                    size: sizes[sample_idx],
                    is_sync: true, // refined via stss when present
                    decode_index: sample_idx as u64,
                    pts: pts_base[sample_idx] - visible_origin,
                });
                off += sizes[sample_idx] as u64;
                sample_idx += 1;
            }
        }
        // stss sync samples (optional)
        if let Ok(stss) = self.find(stbl, b"stss") {
            let n = u32be(stss, 4) as usize;
            let mut sync: Vec<u64> = (0..n).map(|i| u32be(stss, 8 + 4 * i) as u64).collect();
            sync.sort_unstable();
            let mut si = 0usize;
            for s in &mut samples {
                s.is_sync = si < sync.len() && s.decode_index + 1 == sync[si];
                if s.is_sync {
                    si += 1;
                }
            }
        }
        Ok(samples)
    }
}

/// ctts v0 offsets are unsigned; v1 offsets are signed. Entries are run lengths
/// in decode order, not a permutation of the sample table.
fn apply_composition_offsets(timestamps: &mut [i64], ctts: &[u8]) -> MediaResult<()> {
    let invalid = || MediaError::InvalidMetadata("invalid ctts table".into());
    if ctts.len() < 8 || ctts[0] > 1 {
        return Err(invalid());
    }
    let entries = u32be(ctts, 4) as usize;
    if entries > (ctts.len() - 8) / 8 {
        return Err(invalid());
    }
    let mut cursor = 0usize;
    for i in 0..entries {
        let start = 8 + i * 8;
        let count = u32be(ctts, start) as usize;
        let raw = u32be(ctts, start + 4);
        let offset = if ctts[0] == 1 {
            raw as i32 as i64
        } else {
            raw as i64
        };
        let end = cursor
            .checked_add(count)
            .filter(|&n| n <= timestamps.len())
            .ok_or_else(invalid)?;
        for timestamp in &mut timestamps[cursor..end] {
            *timestamp = timestamp.checked_add(offset).ok_or_else(invalid)?;
        }
        cursor = end;
    }
    if cursor != timestamps.len() {
        return Err(invalid());
    }
    Ok(())
}

/// First edit-list entry's media_time (timescale units). Version 0 stores it
/// as i32 at offset 12; version 1 as i64 at offset 16. Returns 0 if empty.
fn parse_elst_media_time(b: &[u8]) -> i64 {
    if b.len() < 8 {
        return 0;
    }
    let version = b[0];
    let count = u32be(b, 4);
    if count == 0 {
        return 0;
    }
    if version == 1 {
        // segment_duration(8) + media_time(8)
        if b.len() < 16 + 8 {
            return 0;
        }
        i64::from_be_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]])
    } else {
        // segment_duration(4) + media_time(4)
        if b.len() < 8 + 8 {
            return 0;
        }
        u32be(b, 12) as i32 as i64
    }
}

fn parse_mdhd(b: &[u8]) -> (u32, u64) {
    let version = b[0];
    if version == 1 {
        // version/flags(4) creation(8) modification(8) timescale(4) duration(8)
        let timescale = u32be(b, 20);
        let duration = u64::from_be_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
        (timescale, duration)
    } else {
        // version/flags(4) creation(4) modification(4) timescale(4) duration(4)
        let timescale = u32be(b, 12);
        let duration = u32be(b, 16) as u64;
        (timescale, duration)
    }
}

fn parse_stsd(b: &[u8]) -> MediaResult<(CodecId, u32, u32, Vec<u8>)> {
    // b = stsd body: version/flags(4) entry_count(4) then entries
    let entry = &b[8..];
    let (etyp, ebody, _) = {
        let size = u32be(entry, 0) as usize;
        (
            [entry[4], entry[5], entry[6], entry[7]],
            &entry[8..size],
            size,
        )
    };
    // VisualSampleEntry: 6 reserved + data_ref_index(2) + pre_defined/reserved(2+2+12) + width(2) height(2) ...
    let width = u16::from_be_bytes([ebody[24], ebody[25]]) as u32;
    let height = u16::from_be_bytes([ebody[26], ebody[27]]) as u32;
    let codec = match &etyp {
        b"avc1" | b"avc3" => CodecId::Avc1,
        b"hvc1" | b"hev1" => CodecId::Hvc1,
        b"mp4a" => CodecId::Mp4a,
        _ => CodecId::Other,
    };
    // config box is the last child of the entry
    let mut cfg = Vec::new();
    let mut cur = 78usize; // 8 (entry header) + 70 (visual sample entry fixed part)
    while cur + 8 <= ebody.len() {
        let size = u32be(ebody, cur) as usize;
        let t = [
            ebody[cur + 4],
            ebody[cur + 5],
            ebody[cur + 6],
            ebody[cur + 7],
        ];
        if t == *b"avcC" || t == *b"hvcC" {
            cfg = ebody[cur + 8..cur + size].to_vec();
        }
        if size < 8 {
            break;
        }
        cur += size;
    }
    Ok((codec, width, height, cfg))
}

/// Convert AVCC length-prefixed samples to Annex-B with start codes.
pub fn to_annexb(config: &[u8], sample: &[u8], sps: &[u8], pps: &[u8]) -> Vec<u8> {
    let _ = config;
    let mut out = Vec::with_capacity(sample.len() + 32);
    out.extend_from_slice(&[0, 0, 0, 1]);
    out.extend_from_slice(sps);
    out.extend_from_slice(&[0, 0, 0, 1]);
    out.extend_from_slice(pps);
    let mut cur = 0usize;
    while cur + 4 <= sample.len() {
        let len = u32be(sample, cur) as usize;
        cur += 4;
        if cur + len > sample.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[cur..cur + len]);
        cur += len;
    }
    out
}

/// Extract SPS/PPS from avcC payload (ISO 14496-15).
pub fn parse_avcc(avcc: &[u8]) -> MediaResult<(Vec<u8>, Vec<u8>)> {
    if avcc.len() < 7 {
        return Err(MediaError::InvalidMetadata("short avcC".into()));
    }
    let n_sps = (avcc[5] & 0x1f) as usize;
    let mut cur = 6usize;
    let mut sps = Vec::new();
    for _ in 0..n_sps {
        if cur + 2 > avcc.len() {
            break;
        }
        let l = u16::from_be_bytes([avcc[cur], avcc[cur + 1]]) as usize;
        cur += 2;
        if cur + l > avcc.len() {
            break;
        }
        sps.extend_from_slice(&avcc[cur..cur + l]);
        cur += l;
    }
    if cur >= avcc.len() {
        return Ok((sps, Vec::new()));
    }
    let n_pps = avcc[cur] as usize;
    cur += 1;
    let mut pps = Vec::new();
    for _ in 0..n_pps {
        if cur + 2 > avcc.len() {
            break;
        }
        let l = u16::from_be_bytes([avcc[cur], avcc[cur + 1]]) as usize;
        cur += 2;
        if cur + l > avcc.len() {
            break;
        }
        pps.extend_from_slice(&avcc[cur..cur + l]);
        cur += l;
    }
    Ok((sps, pps))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = r"bench/videos/50cda54c6dada90e.mp4";

    fn ctts(version: u8, entries: &[(u32, u32)]) -> Vec<u8> {
        let mut bytes = vec![version, 0, 0, 0];
        bytes.extend_from_slice(&(entries.len() as u32).to_be_bytes());
        for &(count, offset) in entries {
            bytes.extend_from_slice(&count.to_be_bytes());
            bytes.extend_from_slice(&offset.to_be_bytes());
        }
        bytes
    }

    #[test]
    fn composition_offsets_respect_version_signedness_and_runs() {
        let mut unsigned = [0, 100, 200];
        apply_composition_offsets(&mut unsigned, &ctts(0, &[(2, u32::MAX), (1, 0)])).unwrap();
        assert_eq!(unsigned, [4294967295, 4294967395, 200]);
        let mut signed = [0, 100, 200];
        apply_composition_offsets(&mut signed, &ctts(1, &[(1, (-20i32) as u32), (2, 50)])).unwrap();
        assert_eq!(signed, [-20, 150, 250]);
    }

    #[test]
    fn composition_offsets_reject_invalid_tables_and_overflow() {
        for bytes in [
            vec![],
            ctts(2, &[(2, 0)]),
            ctts(0, &[(1, 0)]),
            ctts(0, &[(3, 0)]),
            ctts(0, &[(u32::MAX, 0)]),
            ctts(0, &[(2, 0)])[..12].to_vec(),
        ] {
            assert!(apply_composition_offsets(&mut [0, 100], &bytes).is_err());
        }
        assert!(apply_composition_offsets(&mut [i64::MAX], &ctts(0, &[(1, 1)])).is_err());
    }

    #[test]
    fn parse_fixture_track() {
        let f = Mp4File::open(FIXTURE).expect("open");
        let (ti, samples) = f.first_video_track().expect("track");
        assert_eq!(ti.codec, CodecId::Avc1);
        assert_eq!(ti.width, 1152);
        assert_eq!(ti.height, 720);
        assert_eq!(ti.timescale, 12800); // 25 fps * 512 = 12800
        assert!(!samples.is_empty());
        assert_eq!(
            samples.len(),
            1800,
            "sample count must match ffprobe nb_frames"
        );
        assert!(!ti.config.is_empty(), "avcC must be present");
    }

    #[test]
    fn avcc_has_sps_pps() {
        let f = Mp4File::open(FIXTURE).expect("open");
        let (ti, _) = f.first_video_track().expect("track");
        let (sps, pps) = parse_avcc(&ti.config).expect("avcc");
        assert!(!sps.is_empty());
        assert_eq!(sps[0] & 0x1f, 7, "NAL type must be SPS(7)");
        assert!(!pps.is_empty());
        assert_eq!(pps[0] & 0x1f, 8, "NAL type must be PPS(8)");
    }

    #[test]
    fn first_sample_is_annexb_keyframe() {
        let f = Mp4File::open(FIXTURE).expect("open");
        let (ti, samples) = f.first_video_track().expect("track");
        let (sps, pps) = parse_avcc(&ti.config).expect("avcc");
        let data = std::fs::read(FIXTURE).expect("read");
        let s = &samples[0];
        let raw = &data[s.offset as usize..(s.offset + s.size as u64) as usize];
        let annexb = to_annexb(&ti.config, raw, &sps, &pps);
        assert_eq!(&annexb[0..4], &[0, 0, 0, 1]);
        assert!(annexb.len() > raw.len());
    }
}
