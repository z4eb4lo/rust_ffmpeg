//! Engine: metadata cache + decoder factory + multi-output routing.

pub mod cache;
pub mod engine;

pub use cache::MetadataCache;
pub use engine::{Backend, Engine, EngineOptions};
