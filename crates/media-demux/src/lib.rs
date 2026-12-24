//! Minimal MP4/ISO-BMFF demuxer: moov/trak/mdia/min/stbl walk, avcC/hvcC
//! extraction, sample table (stsd/stts/stsc/stsz/stco/co64) for H.264/HEVC
//! access units in decode order. No dependencies beyond std.

pub mod mp4;

pub use mp4::{parse_avcc, to_annexb, CodecId, Mp4File, Sample, TrackInfo};