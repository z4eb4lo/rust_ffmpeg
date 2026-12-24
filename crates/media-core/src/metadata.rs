#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VideoMetadata {
    pub width: u32,
    pub height: u32,
    pub codec: String,
    pub pixel_format: String,
    /// Seconds as f64; None when unknown.
    pub duration: Option<f64>,
    /// Decoded frame count from container metadata; None when unknown.
    pub frame_count: Option<u64>,
    pub fps_num: u32,
    pub fps_den: u32,
    /// avg_frame_rate numerator/denominator (the real playback rate, e.g.
    /// 63450/2117 for 29.97 VFR-ish sources). Used for fps-filter sampling.
    pub avg_fps_num: u32,
    pub avg_fps_den: u32,
    pub time_base_num: i32,
    pub time_base_den: i32,
    pub container: Option<String>,
    /// Color matrix as reported by ffprobe (e.g. "bt709", "smpte170m",
    /// "unknown"); empty/unknown means the FFmpeg default table.
    pub color_space: String,
    /// Color range as reported by ffprobe ("tv" = limited, "pc" = full);
    /// empty when unspecified.
    pub color_range: String,
}

impl VideoMetadata {
    pub fn fps(&self) -> f64 {
        if self.fps_den == 0 {
            0.0
        } else {
            self.fps_num as f64 / self.fps_den as f64
        }
    }

    /// Average (playback) frame rate, falling back to r_frame_rate when the
    /// container does not report avg_frame_rate.
    pub fn avg_fps(&self) -> f64 {
        if self.avg_fps_den != 0 && self.avg_fps_num != 0 {
            self.avg_fps_num as f64 / self.avg_fps_den as f64
        } else {
            self.fps()
        }
    }
}
