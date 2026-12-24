use std::fmt;

/// Uniform error type for the engine. Messages must be actionable and
/// must not embed raw binary payloads.
#[derive(Debug, Clone)]
pub enum MediaError {
    FileNotFound(String),
    AccessDenied(String),
    NetworkError(String),
    UnsupportedContainer(String),
    UnsupportedCodec(String),
    UnsupportedPixelFormat(String),
    InvalidMetadata(String),
    InvalidPacket(String),
    CorruptedStream(String),
    ProbeFailed(String),
    DecoderUnavailable(String),
    DecoderInitializationFailed(String),
    GpuOutOfMemory(String),
    CpuOutOfMemory { requested: u64 },
    IncompleteFrame { expected: usize, got: usize },
    IncompleteDecode(String),
    Timeout(String),
    Cancelled(String),
    InternalError(String),
}

impl fmt::Display for MediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileNotFound(p) => write!(f, "file not found: {p}"),
            Self::AccessDenied(p) => write!(f, "access denied: {p}"),
            Self::NetworkError(m) => write!(f, "network error: {m}"),
            Self::UnsupportedContainer(m) => write!(f, "unsupported container: {m}"),
            Self::UnsupportedCodec(m) => write!(f, "unsupported codec: {m}"),
            Self::UnsupportedPixelFormat(m) => write!(f, "unsupported pixel format: {m}"),
            Self::InvalidMetadata(m) => write!(f, "invalid metadata: {m}"),
            Self::InvalidPacket(m) => write!(f, "invalid packet: {m}"),
            Self::CorruptedStream(m) => write!(f, "corrupted stream: {m}"),
            Self::ProbeFailed(m) => write!(f, "probe failed: {m}"),
            Self::DecoderUnavailable(m) => write!(f, "decoder unavailable: {m}"),
            Self::DecoderInitializationFailed(m) => {
                write!(f, "decoder initialization failed: {m}")
            }
            Self::GpuOutOfMemory(m) => write!(f, "gpu out of memory: {m}"),
            Self::CpuOutOfMemory { requested } => {
                write!(f, "cpu out of memory: requested {requested} bytes")
            }
            Self::IncompleteFrame { expected, got } => {
                write!(f, "incomplete frame: expected {expected} bytes, got {got}")
            }
            Self::IncompleteDecode(m) => write!(f, "incomplete decode: {m}"),
            Self::Timeout(m) => write!(f, "timeout: {m}"),
            Self::Cancelled(m) => write!(f, "cancelled: {m}"),
            Self::InternalError(m) => write!(f, "internal error: {m}"),
        }
    }
}

impl std::error::Error for MediaError {}

pub type MediaResult<T> = Result<T, MediaError>;

/// Status vocabulary mirroring the legacy pipeline pipeline so that
/// compatibility adapters can map results 1:1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeStatus {
    Ok,
    Incomplete,
    ProbeFailed,
    DecodeFailed,
    Unsupported,
    Timeout,
    Cancelled,
}
