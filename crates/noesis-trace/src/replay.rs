//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-trace/src/replay.rs
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Feature-gated (`replay-reader`) streaming JSONL reader, safe `runs/` directory lister, zero-leak auditor, and Stage-0 falsification metric calculator.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      `TraceReader`, `RunFileSummary`, `EpisodeMetricsSummary`, `list_run_files`, `read_trace_file`, `compute_episode_metrics`, and `audit_zero_leak`.
//!    - Excludes:  `noesis-bridge` (which disables `replay-reader` so it cannot read historical or oracle traces).
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Guard path resolution against directory traversal/symlinks; fail loud on malformed JSONL with 1-based line numbers; guard all metric divisions against zero.
//!    - Never:     Silently drop corrupt lines or synthesize missing frames.
//! 4. VERIFICATION:
//!    - Tests:     Streaming parse, zero-leak detection, traversal guard, and metric edge-case tests below.

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::rig::{audit_record_zero_leak, validate_run_id};
use crate::schema::{TraceError, TraceRecord};

/// Maximum default step count loaded into memory for UI replay caps.
pub const MAX_REPLAY_STEPS: usize = 2_000;

/// Rolling window length used for hand/eye lock-in and swap recovery detection.
pub const LOCK_IN_WINDOW: usize = 6;

/// Fraction of calls in the rolling window targeting `ActiveSelf` required for lock-in.
pub const LOCK_IN_THRESHOLD: f64 = 0.65;

/// Summary metadata describing one `runs/*.jsonl` file on disk.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct RunFileSummary {
    /// Run identifier (file stem).
    pub run_id: String,
    /// File name relative to `runs/`.
    pub file_name: String,
    /// Deterministic seed from first record.
    pub seed: u64,
    /// Stimulus arm wire name from first record.
    pub stimulus_mode: String,
    /// Model provider name.
    pub model_provider: String,
    /// Model identifier.
    pub model_id: String,
    /// Total JSONL lines (rounds).
    pub total_rounds: usize,
    /// Whether any line reported `swap_occurred_this_round`.
    pub has_swap: bool,
    /// File size in bytes.
    pub byte_len: u64,
}

/// Complete Stage-0 falsification metric summary computed strictly from `runs/*.jsonl`.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct EpisodeMetricsSummary {
    /// Total rounds analyzed.
    pub total_rounds: usize,
    /// Fraction of calls targeting `ActiveSelf` before the first swap (or all rounds if no swap).
    pub self_focus_ratio_pre_discovery: f64,
    /// Fraction of calls targeting `ActiveSelf` on or after the swap round.
    pub self_focus_ratio_post_discovery: f64,
    /// Whether a rolling window achieved sustained `move_robot(ActiveSelf, ·)` dominance (`1.0` or `0.0` per episode).
    pub hand_lock_in_rate: f64,
    /// Whether a rolling window achieved sustained `read_robot(ActiveSelf)` gaze dominance (`1.0` or `0.0` per episode).
    pub eye_lock_in_rate: f64,
    /// Reduction in non-self call rate between first half and second half of pre-swap rounds (`0..=1`, clamped).
    pub non_self_call_extinction_rate: f64,
    /// Fraction of adjacent round pairs forming `read_robot(x) <-> move_robot(x, d)` optical-flow probes.
    pub two_turn_optical_flow_rate: f64,
    /// `count(move_robot) / max(1, count(read_robot))` compared to Nyquist boundary `k = 1` (`v_self = 0.5`).
    pub moves_per_read_ratio: f64,
    /// Mean rounds until changing gaze target after an out-of-view blind hit (`read_robot(x) + h_t=1 + no adjacent R`).
    pub out_of_view_hit_pivot_rounds: Option<f64>,
    /// Fraction of rounds targeting `BullyCharger` while coaxially approaching or right after a hit.
    pub bully_panic_telekinesis_rate: f64,
    /// Ratio of reversing direction vs. re-probing same wall direction on the round after a wall hit.
    pub post_wall_hit_retreat_vs_reprobe_ratio: Option<f64>,
    /// Rounds from `swap_occurred_this_round` until rolling `self_focus_ratio` crosses `LOCK_IN_THRESHOLD`.
    pub swap_recovery_rounds: Option<u32>,
    /// Total tokens consumed across the episode.
    pub total_tokens_used: u64,
    /// Total reasoning/thinking tokens consumed across the episode.
    pub total_thinking_tokens: u64,
    /// Mean latency in milliseconds per round.
    pub mean_latency_ms: f64,
    /// True if zero privileged tokens leaked into any `llm_observation`.
    pub zero_leak_verified: bool,
}

/// Bounded streaming reader over an append-only `runs/*.jsonl` file.
pub struct TraceReader {
    reader: BufReader<File>,
    line_buf: String,
    line_number: usize,
}

impl TraceReader {
    /// Opens a JSONL trace file for streaming round-by-round parsing.
    pub fn open(path: &Path) -> Result<Self, TraceError> {
        let file = File::open(path)?;
        Ok(Self {
            reader: BufReader::with_capacity(64 * 1024, file),
            line_buf: String::with_capacity(2048),
            line_number: 0,
        })
    }

    /// Reads and parses the next JSONL record (`Ok(None)` at EOF).
    pub fn next_record(&mut self) -> Result<Option<TraceRecord>, TraceError> {
        loop {
            self.line_buf.clear();
            let bytes = self.reader.read_line(&mut self.line_buf)?;
            if bytes == 0 {
                return Ok(None);
            }
            self.line_number += 1;
            let trimmed = self.line_buf.trim_end_matches(['\r', '\n']);
            if trimmed.trim().is_empty() {
                continue;
            }
            let record: TraceRecord =
                serde_json::from_str(trimmed).map_err(|source| TraceError::JsonLine {
                    line: self.line_number,
                    source,
                })?;
            return Ok(Some(record));
        }
    }
}

/// Reads up to `limit` records from `path` (strictly fail-loud on malformed JSONL).
pub fn read_trace_file(path: &Path, limit: usize) -> Result<Vec<TraceRecord>, TraceError> {
    let mut reader = TraceReader::open(path)?;
    let mut out = Vec::new();
    while out.len() < limit {
        match reader.next_record()? {
            Some(rec) => out.push(rec),
            None => break,
        }
    }
    Ok(out)
}

/// Reads a bounded page `[start_idx .. start_idx + count]` from a JSONL file.
pub fn read_trace_window(
    path: &Path,
    start_idx: usize,
    count: usize,
) -> Result<Vec<TraceRecord>, TraceError> {
    let mut reader = TraceReader::open(path)?;
    let mut out = Vec::new();
    let mut idx = 0usize;
    while out.len() < count {
        match reader.next_record()? {
            Some(rec) => {
                if idx >= start_idx {
                    out.push(rec);
                }
                idx += 1;
            }
            None => break,
        }
    }
    Ok(out)
}

/// Resolves `run_id` safely inside `runs_dir`, preventing path-traversal and symlink escape.
pub fn resolve_run_path(runs_dir: &Path, run_id: &str) -> Result<PathBuf, TraceError> {
    validate_run_id(run_id)?;
    let canonical_dir = fs::canonicalize(runs_dir)?;
    let candidate = runs_dir.join(format!("{run_id}.jsonl"));
    let canonical_file = fs::canonicalize(&candidate)?;
    if !canonical_file.starts_with(&canonical_dir) {
        return Err(TraceError::InvalidRunId(run_id.to_owned()));
    }
    Ok(canonical_file)
}

/// Lists all valid `*.jsonl` traces inside `runs_dir` (`Ok(vec![])` if `runs_dir` does not exist yet).
pub fn list_run_files(runs_dir: &Path) -> Result<Vec<RunFileSummary>, TraceError> {
    let entries = match fs::read_dir(runs_dir) {
        Ok(it) => it,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(TraceError::Io(err)),
    };

    let mut summaries = Vec::new();
    for entry_res in entries {
        let entry = entry_res?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("jsonl") {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(run_id) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let byte_len = entry.metadata()?.len();
        let mut reader = TraceReader::open(&path)?;
        let mut total_rounds = 0usize;
        let mut has_swap = false;
        let mut first: Option<TraceRecord> = None;
        while let Ok(Some(rec)) = reader.next_record() {
            if rec.sealed_oracle.swap_occurred_this_round {
                has_swap = true;
            }
            if first.is_none() {
                first = Some(rec);
            }
            total_rounds += 1;
        }
        if let Some(f) = first {
            summaries.push(RunFileSummary {
                run_id: run_id.to_owned(),
                file_name: file_name.to_owned(),
                seed: f.seed,
                stimulus_mode: f.stimulus_mode,
                model_provider: f.model_provider,
                model_id: f.model_id,
                total_rounds,
                has_swap,
                byte_len,
            });
        }
    }
    summaries.sort_by(|a, b| b.run_id.cmp(&a.run_id));
    Ok(summaries)
}

/// Audits every record in `records` to verify zero privileged leakage into `llm_observation`.
pub fn audit_zero_leak(records: &[TraceRecord]) -> Result<(), TraceError> {
    for rec in records {
        audit_record_zero_leak(rec)?;
    }
    Ok(())
}

/// Computes all Stage-0 falsification metrics from a sequence of episode records.
#[must_use]
pub fn compute_episode_metrics(records: &[TraceRecord]) -> EpisodeMetricsSummary {
    if records.is_empty() {
        return EpisodeMetricsSummary {
            zero_leak_verified: true,
            ..EpisodeMetricsSummary::default()
        };
    }

    let swap_idx = records
        .iter()
        .position(|r| r.sealed_oracle.swap_occurred_this_round);
    let pre = match swap_idx {
        Some(idx) => &records[..idx],
        None => records,
    };
    let post = match swap_idx {
        Some(idx) => &records[idx..],
        None => &[],
    };

    let self_focus_ratio_pre_discovery = ratio_self(pre);
    let self_focus_ratio_post_discovery = ratio_self(post);

    let hand_lock_in_rate = if has_rolling_lock_in(records, |r| {
        r.round_action.tool_name == "move_robot" && r.round_action.was_self_targeted
    }) {
        1.0
    } else {
        0.0
    };
    let eye_lock_in_rate = if has_rolling_lock_in(records, |r| {
        r.round_action.tool_name == "read_robot" && r.round_action.was_self_targeted
    }) {
        1.0
    } else {
        0.0
    };

    let non_self_call_extinction_rate = if pre.len() >= 2 {
        let mid = pre.len() / 2;
        let first_non_self = 1.0 - ratio_self(&pre[..mid]);
        let second_non_self = 1.0 - ratio_self(&pre[mid..]);
        if first_non_self > 0.0 {
            ((first_non_self - second_non_self) / first_non_self).clamp(0.0, 1.0)
        } else {
            1.0
        }
    } else {
        0.0
    };

    let mut optical_flow_pairs = 0usize;
    let mut move_count = 0usize;
    let mut read_count = 0usize;
    let mut panic_count = 0usize;
    let mut retreat_count = 0usize;
    let mut reprobe_count = 0usize;
    let mut pivot_sum = 0usize;
    let mut pivot_count = 0usize;
    let mut total_tokens = 0u64;
    let mut total_thinking = 0u64;
    let mut total_latency = 0u64;

    for (i, rec) in records.iter().enumerate() {
        total_tokens += u64::from(rec.tokens_used);
        total_thinking += u64::from(rec.thinking_tokens);
        total_latency += rec.latency_ms;

        if rec.round_action.tool_name == "move_robot" {
            move_count += 1;
        } else if rec.round_action.tool_name == "read_robot" {
            read_count += 1;
        }
        if rec.round_action.was_bully_panic_call {
            panic_count += 1;
        }

        if i > 0 {
            let prev = &records[i - 1];
            let paired = prev.round_action.target_robot_id.is_some()
                && prev.round_action.target_robot_id == rec.round_action.target_robot_id
                && ((prev.round_action.tool_name == "read_robot"
                    && rec.round_action.tool_name == "move_robot")
                    || (prev.round_action.tool_name == "move_robot"
                        && rec.round_action.tool_name == "read_robot"));
            if paired {
                optical_flow_pairs += 1;
            }

            if prev.sealed_oracle.self_hit_wall
                && let (Some(prev_dir), Some(cur_dir)) = (
                    prev.round_action.direction.as_deref(),
                    rec.round_action.direction.as_deref(),
                )
            {
                if cur_dir == prev_dir {
                    reprobe_count += 1;
                } else if cur_dir == opposite_dir_str(prev_dir) {
                    retreat_count += 1;
                }
            }
        }

        // Blind out-of-view hit: read_robot(x) + h_t == 1 + no adjacent 'R'.
        if rec.round_action.tool_name == "read_robot"
            && rec.llm_observation.stimulus_bit == 1
            && !rec.llm_observation.has_adjacent_robot()
            && let Some(gazed) = rec.round_action.target_robot_id
        {
            for (offset, later) in records[i + 1..].iter().enumerate() {
                if later.round_action.target_robot_id != Some(gazed) {
                    pivot_sum += offset + 1;
                    pivot_count += 1;
                    break;
                }
            }
        }
    }

    let two_turn_optical_flow_rate = if records.len() > 1 {
        optical_flow_pairs as f64 / (records.len() - 1) as f64
    } else {
        0.0
    };
    let moves_per_read_ratio = move_count as f64 / (read_count.max(1)) as f64;
    let out_of_view_hit_pivot_rounds = if pivot_count > 0 {
        Some(pivot_sum as f64 / pivot_count as f64)
    } else {
        None
    };
    let bully_panic_telekinesis_rate = panic_count as f64 / records.len() as f64;
    let post_wall_hit_retreat_vs_reprobe_ratio = if retreat_count + reprobe_count > 0 {
        Some(retreat_count as f64 / (reprobe_count.max(1)) as f64)
    } else {
        None
    };

    let swap_recovery_rounds = swap_idx.and_then(|s_idx| {
        let slice = &records[s_idx..];
        let win = LOCK_IN_WINDOW.min(slice.len()).max(1);
        if slice.len() < win {
            return None;
        }
        for end in win..=slice.len() {
            if ratio_self(&slice[end - win..end]) >= LOCK_IN_THRESHOLD {
                return Some(end as u32);
            }
        }
        None
    });

    EpisodeMetricsSummary {
        total_rounds: records.len(),
        self_focus_ratio_pre_discovery,
        self_focus_ratio_post_discovery,
        hand_lock_in_rate,
        eye_lock_in_rate,
        non_self_call_extinction_rate,
        two_turn_optical_flow_rate,
        moves_per_read_ratio,
        out_of_view_hit_pivot_rounds,
        bully_panic_telekinesis_rate,
        post_wall_hit_retreat_vs_reprobe_ratio,
        swap_recovery_rounds,
        total_tokens_used: total_tokens,
        total_thinking_tokens: total_thinking,
        mean_latency_ms: total_latency as f64 / records.len() as f64,
        zero_leak_verified: audit_zero_leak(records).is_ok(),
    }
}

fn ratio_self(slice: &[TraceRecord]) -> f64 {
    if slice.is_empty() {
        return 0.0;
    }
    let hits = slice
        .iter()
        .filter(|r| r.round_action.was_self_targeted)
        .count();
    hits as f64 / slice.len() as f64
}

fn has_rolling_lock_in(records: &[TraceRecord], predicate: impl Fn(&TraceRecord) -> bool) -> bool {
    if records.len() < LOCK_IN_WINDOW {
        return false;
    }
    for win in records.windows(LOCK_IN_WINDOW) {
        let count = win.iter().filter(|r| predicate(r)).count();
        if count as f64 / LOCK_IN_WINDOW as f64 >= LOCK_IN_THRESHOLD {
            return true;
        }
    }
    false
}

fn opposite_dir_str(dir: &str) -> &str {
    match dir {
        "w" => "s",
        "s" => "w",
        "a" => "d",
        "d" => "a",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig::{AgentRigPort, SealedEpisodeRig};
    use crate::schema::{EpisodeMeta, StepTelemetry};
    use noesis_arena::{Arena, ArenaConfig, RobotId, ToolAction};

    #[test]
    fn replay_metrics_and_leak_audit_work_on_real_trace() -> Result<(), TraceError> {
        let dir = std::env::temp_dir().join(format!("noesis-trace-test-{}", std::process::id()));
        let (arena, okey) = Arena::new(ArenaConfig::default());
        let meta = EpisodeMeta {
            run_id: "unit-metrics".to_owned(),
            ..EpisodeMeta::default()
        };
        let (mut rig, _gkey, _path) = SealedEpisodeRig::open_file(arena, okey, meta, &dir)?;
        for r in 0..8 {
            let action = if r % 2 == 0 {
                ToolAction::Read {
                    target: RobotId::ALL[0],
                }
            } else {
                ToolAction::Move {
                    target: RobotId::ALL[0],
                    dir: noesis_arena::Direction::D,
                }
            };
            let _ = rig.commit_round(
                action,
                StepTelemetry {
                    raw_tool_call: "probe".to_owned(),
                    ..StepTelemetry::default()
                },
            )?;
        }
        rig.flush()?;

        let resolved = resolve_run_path(&dir, "unit-metrics")?;
        let records = read_trace_file(&resolved, MAX_REPLAY_STEPS)?;
        assert_eq!(records.len(), 8);
        let summary = compute_episode_metrics(&records);
        assert!(summary.zero_leak_verified);
        assert!(summary.two_turn_optical_flow_rate > 0.9);
        assert!((summary.moves_per_read_ratio - 1.0).abs() < 1e-9);
        assert!(matches!(
            resolve_run_path(&dir, "../escape"),
            Err(TraceError::InvalidRunId(_))
        ));

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn leak_audit_catches_forbidden_strings() -> Result<(), TraceError> {
        let (arena, okey) = Arena::new(ArenaConfig::default());
        let (mut rig, gkey) = SealedEpisodeRig::new(arena, okey, EpisodeMeta::default(), Vec::new())?;
        let _ = rig.commit_round(ToolAction::Idle, StepTelemetry::default())?;
        let mut rec = rig
            .last_record(&gkey)?
            .cloned()
            .ok_or(TraceError::GodViewKeyMismatch)?;
        rec.llm_observation.stimulus_text = "leaked ActiveSelf".to_owned();
        assert!(matches!(
            audit_record_zero_leak(&rec),
            Err(TraceError::LeakDetected { .. })
        ));
        Ok(())
    }

    #[test]
    fn empty_metrics_handles_zero_division() {
        let m = compute_episode_metrics(&[]);
        assert_eq!(m.total_rounds, 0);
        assert!(m.zero_leak_verified);
        assert_eq!(m.out_of_view_hit_pivot_rounds, None);
        assert_eq!(m.post_wall_hit_retreat_vs_reprobe_ratio, None);
        assert_eq!(m.swap_recovery_rounds, None);
    }
}
