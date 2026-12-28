//! PyO3 bindings: Engine exposed to Python with legacy-compatible API.

use media_core::error::MediaError;
use media_pipeline::{Backend, Engine, EngineOptions};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTimeoutError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

fn to_py_err(e: MediaError) -> PyErr {
    match e {
        MediaError::Timeout(_) => PyTimeoutError::new_err(e.to_string()),
        MediaError::CpuOutOfMemory { .. } => PyMemoryError::new_err(e.to_string()),
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

/// A panic would surface as BaseException and kill the stage; report it as an
/// ordinary error of this one video instead.
fn guarded<T>(f: impl FnOnce() -> Result<T, MediaError>) -> Result<T, MediaError> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        Err(MediaError::InternalError(format!("panic: {msg}")))
    })
}

/// The engine holds only a metadata cache, so it stays usable after a panic.
fn lock(m: &Mutex<Engine>) -> MutexGuard<'_, Engine> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn status_str(s: media_core::error::DecodeStatus) -> &'static str {
    use media_core::error::DecodeStatus as D;
    match s {
        D::Ok => "ok",
        D::Incomplete => "incomplete",
        D::ProbeFailed => "probe_failed",
        D::DecodeFailed => "decode_failed",
        D::Unsupported => "unsupported",
        D::Timeout => "timeout",
        D::Cancelled => "cancelled",
    }
}

#[pyclass]
struct PyEngine {
    inner: Mutex<Engine>,
}

#[pymethods]
impl PyEngine {
    #[new]
    #[pyo3(signature = (backend = "auto", ffmpeg_bin = "ffmpeg"))]
    fn new(backend: &str, ffmpeg_bin: &str) -> PyResult<Self> {
        let b = match backend {
            "auto" => Backend::Auto,
            "ffmpeg" => Backend::Ffmpeg,
            "nvdec" => Backend::Nvdec,
            other => return Err(PyRuntimeError::new_err(format!("unknown backend: {other}"))),
        };
        Ok(Self {
            inner: Mutex::new(Engine::new(EngineOptions {
                backend: b,
                ffmpeg_bin: ffmpeg_bin.to_string(),
            })),
        })
    }

    #[staticmethod]
    fn version() -> &'static str {
        Engine::version()
    }

    #[staticmethod]
    fn sample_positions(duration: f64, fps: f64, step: u64, limit: u64) -> Vec<u64> {
        Engine::sample_positions(duration, fps, step, limit)
    }

    fn probe(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyDict>> {
        let meta = lock(&self.inner).probe(path).map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("width", meta.width)?;
        d.set_item("height", meta.height)?;
        d.set_item("codec", &meta.codec)?;
        d.set_item("pix_fmt", &meta.pixel_format)?;
        d.set_item("duration", meta.duration)?;
        d.set_item("nb_frames", meta.frame_count)?;
        d.set_item("fps", meta.fps())?;
        d.set_item("container", &meta.container)?;
        Ok(d.into())
    }

    /// Legacy decode.decode_video: -> (frames: list[bytes], actual: list[int], status: str)
    #[pyo3(signature = (path, positions, hwaccel = false, size = None))]
    fn decode_video(
        &self,
        py: Python<'_>,
        path: String,
        positions: Vec<u64>,
        hwaccel: bool,
        size: Option<u32>,
    ) -> PyResult<(Vec<Py<PyBytes>>, Vec<u64>, &'static str)> {
        let engine = &self.inner;
        let (frames, actual, status) = py
            .allow_threads(move || {
                guarded(|| lock(engine).decode_video(&path, &positions, hwaccel, size))
            })
            .map_err(to_py_err)?;
        let out: Vec<Py<PyBytes>> = frames
            .into_iter()
            .map(|f| PyBytes::new(py, &f.data).into())
            .collect();
        Ok((out, actual, status_str(status)))
    }

    /// Streaming decode: calls `on_frame(position, rgb24_bytes)` for every
    /// requested frame in display order and returns the status. An exception in
    /// the callback stops decoding and propagates. The callback must not call
    /// back into the same engine.
    #[pyo3(signature = (path, positions, on_frame, hwaccel = true, timeout = None))]
    fn decode_each(
        &self,
        py: Python<'_>,
        path: String,
        positions: Vec<u64>,
        on_frame: Py<PyAny>,
        hwaccel: bool,
        timeout: Option<f64>,
    ) -> PyResult<&'static str> {
        let engine = &self.inner;
        let mut raised: Option<PyErr> = None;
        let slot = &mut raised;
        let timeout = timeout.map(|t| Duration::from_secs_f64(t.max(0.0)));
        let res = py.allow_threads(move || {
            guarded(|| {
                lock(engine).decode_each(&path, &positions, hwaccel, None, timeout, &mut |pos, f| {
                    Python::with_gil(|py| {
                        let data = PyBytes::new_with(py, f.data.len(), |b| {
                            b.copy_from_slice(&f.data);
                            Ok(())
                        });
                        data.and_then(|d| on_frame.call1(py, (pos, d)))
                            .map(|_| ())
                            .map_err(|e| {
                                *slot = Some(e);
                                MediaError::Cancelled("on_frame raised".into())
                            })
                    })
                })
            })
        });
        match raised {
            Some(e) => Err(e),
            None => res.map(status_str).map_err(to_py_err),
        }
    }

    /// Legacy gray_loader.load_frames: -> bytes [T, h, w] uint8 gray.
    #[pyo3(signature = (path, fps = 5.0, max_frames = 400, w = 320, h = 180))]
    fn load_gray_frames(
        &self,
        py: Python<'_>,
        path: String,
        fps: f64,
        max_frames: u64,
        w: u32,
        h: u32,
    ) -> PyResult<Py<PyBytes>> {
        let engine = &self.inner;
        let num = (fps * 1.0).round() as u32;
        let den = 1u32;
        let data = py
            .allow_threads(move || {
                let mut e = lock(engine);
                e.load_gray_frames(&path, num, den, max_frames, w, h)
            })
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &data).into())
    }

    /// NVDEC gray path: direct NVDEC decode -> bicubic gray (GPU for Default
    /// colorspace, CPU bt709 cascade). fps expressed as num/den; stride =
    /// round(src_fps*den/num). Byte-exact vs the ffmpeg gray path on CFR sources.
    #[pyo3(signature = (path, fps_num = 5, fps_den = 1, max_frames = 400, w = 320, h = 180))]
    fn load_gray_frames_nvdec(
        &self,
        py: Python<'_>,
        path: String,
        fps_num: u32,
        fps_den: u32,
        max_frames: u64,
        w: u32,
        h: u32,
    ) -> PyResult<Py<PyBytes>> {
        let engine = &self.inner;
        let data = py
            .allow_threads(move || {
                let mut e = lock(engine);
                e.load_gray_frames_nvdec(&path, fps_num, fps_den, max_frames, w, h)
            })
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &data).into())
    }

    /// Legacy frame_sampler path: everyNth + stretch scale, RGB24.
    /// Returns list of (bytes, frame_index) tuples.
    #[pyo3(signature = (path, step = 4, max_frames = 2000, size = 224))]
    fn iter_mobile_frames(
        &self,
        py: Python<'_>,
        path: String,
        step: u64,
        max_frames: u64,
        size: u32,
    ) -> PyResult<Vec<(Py<PyBytes>, u64)>> {
        let engine = &self.inner;
        let frames = py
            .allow_threads(move || {
                let mut e = lock(engine);
                e.iter_mobile_frames(&path, step, max_frames, size)
            })
            .map_err(to_py_err)?;
        Ok(frames
            .into_iter()
            .map(|(f, idx)| (PyBytes::new(py, &f.data).into(), idx))
            .collect())
    }
}

#[pyfunction]
#[pyo3(signature = (duration, fps, step, limit))]
fn sample_positions(duration: f64, fps: f64, step: u64, limit: u64) -> Vec<u64> {
    Engine::sample_positions(duration, fps, step, limit)
}

#[pymodule]
fn _rustmedia(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add_function(wrap_pyfunction!(sample_positions, m)?)?;
    m.add("__version__", Engine::version())?;
    Ok(())
}
