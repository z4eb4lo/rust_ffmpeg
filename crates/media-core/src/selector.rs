//! Frame selection modes matching pipeline semantics.

use std::collections::VecDeque;

/// Which source frames a consumer wants, in decode (display) order.
#[derive(Debug, Clone, PartialEq)]
pub enum FrameSelection {
    All,
    /// Every N-th frame, first frame included (n % step == offset).
    EveryNth { step: u64, offset: u64, limit: Option<u64> },
    /// Explicit sorted-unique source indices.
    Positions { indices: Vec<u64> },
    /// Time-based sampling at `numerator/denominator` fps with FFmpeg `fps`
    /// filter round=near semantics: output slot k covers source pts in
    /// [k*p - p/2, (k+1)*p - p/2); the LAST frame of each slot is emitted,
    /// one frame late (verified empirically against FFmpeg 9.0.2:
    /// 25 fps source, fps=4, 2 s -> source frames [3, 9, 15, 21, 28, 34, 40, 46]).
    Fps {
        numerator: u32,
        denominator: u32,
        limit: Option<u64>,
    },
    Range {
        start: u64,
        end: u64,
        step: u64,
    },
}

/// Streaming cursor: feed decoded frame indices, get which one(s) to emit.
///
/// `advance` returns the source index to emit for this input frame. For the
/// Fps cursor emission is delayed by one frame (the last frame of the slot
/// that just closed), so the returned index may differ from `index`.
#[derive(Debug)]
pub enum SelectionCursor {
    All,
    EveryNth {
        step: u64,
        offset: u64,
        remaining: Option<u64>,
    },
    Positions {
        wanted: VecDeque<u64>,
    },
    Fps {
        period: f64,
        last_slot: i64,
        pending: Option<(u64, f64)>,
        emitted: u64,
        limit: Option<u64>,
    },
    Range {
        start: u64,
        end: u64,
        step: u64,
        emitted: u64,
    },
}

impl SelectionCursor {
    pub fn new(sel: &FrameSelection) -> Self {
        match sel {
            FrameSelection::All => Self::All,
            FrameSelection::EveryNth { step, offset, limit } => Self::EveryNth {
                step: *step,
                offset: *offset,
                remaining: *limit,
            },
            FrameSelection::Positions { indices } => {
                let mut uniq: Vec<u64> = indices.clone();
                uniq.sort_unstable();
                uniq.dedup();
                Self::Positions { wanted: uniq.into_iter().collect() }
            }
            FrameSelection::Fps { numerator, denominator, limit } => {
                let period = *denominator as f64 / *numerator as f64;
                Self::Fps { period, last_slot: i64::MIN, pending: None, emitted: 0, limit: *limit }
            }
            FrameSelection::Range { start, end, step } => Self::Range {
                start: *start,
                end: *end,
                step: (*step).max(1),
                emitted: 0,
            },
        }
    }

    /// Feed one decoded frame (source index + pts in seconds; None when pts
    /// unknown, then index*period is assumed for Fps). Returns the index to
    /// emit now, if any.
    pub fn advance(&mut self, index: u64, pts_sec: Option<f64>) -> Option<u64> {
        match self {
            Self::All => Some(index),
            Self::EveryNth { step, offset, remaining } => {
                if index % *step != *offset {
                    return None;
                }
                if let Some(r) = remaining {
                    if *r == 0 {
                        return None;
                    }
                    *r -= 1;
                }
                Some(index)
            }
            Self::Positions { wanted } => {
                if wanted.front() == Some(&index) {
                    wanted.pop_front();
                    Some(index)
                } else {
                    // Skipped past wanted frames (decoder dropped them).
                    while wanted.front().copied().is_some_and(|w| w < index) {
                        wanted.pop_front();
                    }
                    None
                }
            }
            Self::Fps { period, last_slot, pending, emitted, limit } => {
                let t = pts_sec.unwrap_or(index as f64 * *period);
                let slot = ((t + *period / 2.0) / *period).floor() as i64;
                let mut out = None;
                if slot > *last_slot {
                    if *last_slot != i64::MIN {
                        // A slot closed: emit its last frame if budget allows.
                        if limit.is_none_or(|l| *emitted < l) {
                            if let Some(&(pi, _)) = pending.as_ref() {
                                out = Some(pi);
                                *emitted += 1;
                            }
                        }
                    }
                    *last_slot = slot;
                }
                *pending = Some((index, t));
                out
            }
            Self::Range { start, end, step, emitted } => {
                if index < *start || index > *end {
                    return None;
                }
                if (index - *start) % *step != 0 {
                    return None;
                }
                *emitted += 1;
                Some(index)
            }
        }
    }

    /// End of stream: the Fps cursor may still hold the final slot's frame.
    /// FFmpeg round=near emits the pending frame only when nothing was emitted
    /// yet (single-frame videos); otherwise the trailing slot beyond the last
    /// grid point is dropped (verified: 2 s @ 25 fps, fps=4 -> 8 frames,
    /// source frame 49 in slot 8 not emitted).
    pub fn flush(&mut self) -> Option<u64> {
        if let Self::Fps { pending, emitted, limit, .. } = self {
            if *emitted == 0 {
                if let Some(&(pi, _)) = pending.as_ref() {
                    pending.take();
                    if limit.is_none_or(|l| l > 0) {
                        *emitted += 1;
                        return Some(pi);
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(cursor: &mut SelectionCursor, n: u64, pts: impl Fn(u64) -> Option<f64>) -> Vec<u64> {
        let mut out = Vec::new();
        for i in 0..n {
            if let Some(e) = cursor.advance(i, pts(i)) {
                out.push(e);
            }
        }
        if let Some(e) = cursor.flush() {
            out.push(e);
        }
        out
    }

    #[test]
    fn every_nth_step4() {
        let mut c = SelectionCursor::new(&FrameSelection::EveryNth { step: 4, offset: 0, limit: None });
        assert_eq!(run(&mut c, 17, |_| None), vec![0, 4, 8, 12, 16]);
    }

    #[test]
    fn every_nth_with_limit() {
        let mut c = SelectionCursor::new(&FrameSelection::EveryNth { step: 4, offset: 0, limit: Some(3) });
        assert_eq!(run(&mut c, 40, |_| None), vec![0, 4, 8]);
    }

    #[test]
    fn positions_exact_and_dropped() {
        let mut c = SelectionCursor::new(&FrameSelection::Positions { indices: vec![0, 25, 49] });
        assert_eq!(run(&mut c, 50, |_| None), vec![0, 25, 49]);

        // Decoder dropped frame 25: cursor must not misalign.
        let mut c = SelectionCursor::new(&FrameSelection::Positions { indices: vec![0, 25, 49] });
        let mut out = Vec::new();
        for i in 0..50u64 {
            if i == 25 {
                continue;
            }
            if let Some(e) = c.advance(i, None) {
                out.push(e);
            }
        }
        assert_eq!(out, vec![0, 49]);
    }

    #[test]
    fn positions_dedup_sorted() {
        let mut c = SelectionCursor::new(&FrameSelection::Positions { indices: vec![5, 1, 5, 3] });
        assert_eq!(run(&mut c, 6, |_| None), vec![1, 3, 5]);
    }

    #[test]
    fn fps_25_to_4_matches_ffmpeg_pattern() {
        // Empirical FFmpeg 9.0.2: 2 s @ 25 fps, fps=4 -> [3, 9, 15, 21, 28, 34, 40, 46].
        let mut c = SelectionCursor::new(&FrameSelection::Fps { numerator: 4, denominator: 1, limit: None });
        let out = run(&mut c, 50, |i| Some(i as f64 / 25.0));
        assert_eq!(out, vec![3, 9, 15, 21, 28, 34, 40, 46]);
    }

    #[test]
    fn fps_single_frame_video() {
        let mut c = SelectionCursor::new(&FrameSelection::Fps { numerator: 4, denominator: 1, limit: None });
        assert_eq!(run(&mut c, 1, |_| Some(0.0)), vec![0]);
    }

    #[test]
    fn fps_limit() {
        let mut c = SelectionCursor::new(&FrameSelection::Fps { numerator: 4, denominator: 1, limit: Some(3) });
        let out = run(&mut c, 50, |i| Some(i as f64 / 25.0));
        assert_eq!(out, vec![3, 9, 15]);
    }

    #[test]
    fn range_step() {
        let mut c = SelectionCursor::new(&FrameSelection::Range { start: 4, end: 20, step: 8 });
        assert_eq!(run(&mut c, 25, |_| None), vec![4, 12, 20]);
    }
}
