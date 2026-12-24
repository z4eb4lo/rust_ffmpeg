//! Core types shared by the RustMedia engine.

pub mod error;
pub mod frame;
pub mod metadata;
pub mod sample;
pub mod selector;

pub use error::{MediaError, MediaResult};
pub use frame::{Frame, FrameInfo, PixelFormat};
pub use metadata::VideoMetadata;
pub use selector::{FrameSelection, SelectionCursor};

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
