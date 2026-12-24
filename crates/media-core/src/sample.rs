//! Port of pipeline `decode.sample_positions` — exact semantics
//! (the real legacy implementation, NOT the docstring variant):
//!
//! ```python
//! n = max(1, int(duration * fps))
//! pos = list(range(0, n, max(1, int(step))))
//! if limit and len(pos) > limit:
//!     idx = [round(i * (len(pos) - 1) / (limit - 1)) for i in range(limit)]
//!     pos = [pos[i] for i in sorted(set(idx))]
//! return pos
//! ```
//!
//! No trailing n-1 append. Thinning indexes into `pos` (not linspace over
//! 0..n-1). Python round() = round-half-to-even on the f64 quotient.

/// Returns source frame indices to decode, mirroring the Python function.
/// duration/fps <= 0 or unknown -> empty vec (probe_failed path upstream).
pub fn sample_positions(duration: f64, fps: f64, step: u64, limit: u64) -> Vec<u64> {
    if duration <= 0.0 || fps <= 0.0 {
        return Vec::new();
    }
    let n = (duration * fps) as i64; // Python int() truncates toward zero
    let n = n.max(1) as u64;
    let step = step.max(1);

    let mut pos: Vec<u64> = (0..n).step_by(step as usize).collect();
    if limit > 0 && pos.len() as u64 > limit {
        let len = pos.len() as f64;
        let denom = (limit as f64 - 1.0).max(1.0);
        let mut idx: Vec<usize> = (0..limit)
            .map(|i| {
                let x = (i as f64) * (len - 1.0) / denom;
                // Python round(): round-half-to-even, then index into pos.
                x.round_ties_even() as usize
            })
            .collect();
        idx.sort_unstable();
        idx.dedup();
        let last = pos.len() - 1;
        pos = idx.into_iter().map(|i| pos[i.min(last)]).collect();
    }
    pos
}

#[cfg(test)]
mod tests {
    use super::sample_positions;

    #[test]
    fn two_seconds_25fps_step8() {
        // 50 frames: range(0,50,8) = 0,8,...,48. No n-1 append (real legacy).
        assert_eq!(
            sample_positions(2.0, 25.0, 8, 500),
            vec![0, 8, 16, 24, 32, 40, 48]
        );
    }

    #[test]
    fn limit_thins_by_indexing() {
        // 20s@25fps=500 frames, step8 -> 63 positions > 50. Thin by indexing.
        let pos = sample_positions(20.0, 25.0, 8, 50);
        assert_eq!(pos.len(), 50);
        assert_eq!(pos[0], 0); // idx[0]=0 -> pos[0]=0
        let mut sorted = pos.clone();
        sorted.sort_unstable();
        assert_eq!(pos, sorted);
    }

    #[test]
    fn no_resample_under_limit() {
        let pos = sample_positions(20.0, 25.0, 8, 500);
        assert_eq!(pos.len(), 63); // range(0,500,8) = 0..496 step8 = 63
        assert!(pos.contains(&8));
        assert_eq!(pos.last(), Some(&496));
    }

    #[test]
    fn single_frame_video() {
        assert_eq!(sample_positions(0.04, 25.0, 8, 500), vec![0]);
    }

    #[test]
    fn unknown_duration_returns_empty() {
        assert_eq!(sample_positions(0.0, 25.0, 8, 500), Vec::<u64>::new());
        assert_eq!(sample_positions(-1.0, 25.0, 8, 500), Vec::<u64>::new());
    }

    #[test]
    fn onnx_step16_limit24() {
        // 60s@25fps=1500 frames, step16 -> 94 positions > 24.
        let pos = sample_positions(60.0, 25.0, 16, 24);
        assert_eq!(pos.len(), 24);
        assert_eq!(pos[0], 0);
        // last idx = round(23*93/23)=93 -> pos[93]=93*16=1488.
        assert_eq!(pos[23], 1488);
    }
}
