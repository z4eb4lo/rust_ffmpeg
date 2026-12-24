//! FFmpeg-backed decoding: metadata via ffprobe, frames via rawvideo pipe.
//! Filter strings mirror the legacy pipeline commands exactly so output
//! is byte-compatible for the same inputs.

pub mod ffmpeg;
pub mod metadata;

pub use ffmpeg::{FfmpegDecoder, FfmpegOptions};
pub use metadata::probe_ffprobe;
