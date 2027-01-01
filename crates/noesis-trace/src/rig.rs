//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-trace/src/rig.rs
//! - @math:      (none)
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Wraps `(Arena, OracleKey, Writer)` inside `SealedEpisodeRig`, mints linear `!Clone + !Copy` `GodViewKey`, and implements `AgentRigPort` exposing only `LlmObservation`.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      `GodViewKey`, `AgentRigPort`, `SealedEpisodeRig`, and single-record zero-leak auditing.
//!    - Excludes:  Offline multi-episode replay/metrics (`replay.rs`) and LLM transport (`noesis-bridge`).
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Serialize each JSONL line into one reusable buffer and write via a single `write_all`; verify `GodViewKey` identity on every privileged call.
//!    - Never:     Expose `OracleKey`, `OracleSnapshot`, roles, or full-grid coordinates through `AgentRigPort`.
//! 4. VERIFICATION:
//!    - Tests:     JSONL separation, cross-rig `GodViewKey` rejection, and zero-leak audit unit tests below.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use noesis_arena::{
    Arena, BullyMode, Direction, OracleKey, OracleSnapshot, Round, StimulusMode, ToolAction,
};

use crate::schema::{
    CollisionRecord, EpisodeMeta, LlmObservation, PositionRecord, RoundActionRecord,
    SealedOracleRecord, StepTelemetry, TraceError, TraceRecord, sanitize_thought_excerpt,
    unix_timestamp_ms,
};

static NEXT_RIG_ID: AtomicU64 = AtomicU64::new(1);

/// Forbidden privileged substrings that must never appear inside `llm_observation`.
const LEAK_SUBSTRINGS: [&str; 9] = [
    "ActiveSelf",
    "SwapTarget",
    "InertDecoy",
    "RandomWalker",
    "BullyCharger",
    "sealed_oracle",
    "oracle_seal",
    "bully_cooldown",
    "swap_occurred",
];

/// Linear, non-cloneable, non-copyable capability granting privileged access to one `SealedEpisodeRig`.
#[derive(Debug)]
pub struct GodViewKey {
    rig_id: NonZeroU64,
}

impl GodViewKey {
    fn mint() -> (Self, NonZeroU64) {
        let raw = NEXT_RIG_ID.fetch_add(1, Ordering::Relaxed);
        let id = NonZeroU64::new(raw).unwrap_or(NonZeroU64::MIN);
        (Self { rig_id: id }, id)
    }

    const fn matches(&self, rig_id: NonZeroU64) -> bool {
        self.rig_id.get() == rig_id.get()
    }
}

/// Strictly blind agent-facing port passed into `noesis-bridge` drivers and MCP handlers.
///
/// Exposes zero oracle fields, zero `GodViewKey` operations, and zero bully-override controls.
pub trait AgentRigPort {
    /// Returns the active stimulus label arm name for display metadata only.
    fn stimulus_mode(&self) -> StimulusMode;

    /// Returns the current round number (`0` before the first tool call).
    fn round(&self) -> Round;

    /// Returns the episode round limit.
    fn max_rounds(&self) -> Round;

    /// Returns `true` when the episode has reached `max_rounds`.
    fn is_done(&self) -> bool;

    /// Advances the arena by exactly `1` tick, logs the dual-channel JSONL record, and returns only `LlmObservation`.
    fn commit_round(
        &mut self,
        action: ToolAction,
        telemetry: StepTelemetry,
    ) -> Result<LlmObservation, TraceError>;

    /// Flushes buffered trace output to durable storage.
    fn flush(&mut self) -> Result<(), TraceError>;
}

/// Sealed runtime rig owning `(Arena, OracleKey, Writer)` behind private fields.
pub struct SealedEpisodeRig<W: Write = BufWriter<File>> {
    rig_id: NonZeroU64,
    arena: Arena,
    oracle_key: OracleKey,
    meta: EpisodeMeta,
    writer: W,
    line_buf: String,
    prev_stimulus_bit: u8,
    self_moves_in_epoch: u32,
    last_record: Option<TraceRecord>,
    flush_every_round: bool,
}

impl<W: Write> SealedEpisodeRig<W> {
    /// Wraps an `Arena` and its matching `OracleKey`, returning the sealed rig and a separate linear `GodViewKey`.
    pub fn new(
        arena: Arena,
        oracle_key: OracleKey,
        meta: EpisodeMeta,
        writer: W,
    ) -> Result<(Self, GodViewKey), TraceError> {
        // Validate key ownership immediately before sealing.
        let _ = arena.inspect_oracle(&oracle_key)?;
        let (god_key, rig_id) = GodViewKey::mint();
        Ok((
            Self {
                rig_id,
                arena,
                oracle_key,
                meta,
                writer,
                line_buf: String::with_capacity(2048),
                prev_stimulus_bit: 0,
                self_moves_in_epoch: 0,
                last_record: None,
                flush_every_round: false,
            },
            god_key,
        ))
    }

    /// Configures whether each committed round flushes the writer immediately (used by MCP & live Studio).
    pub fn set_flush_every_round(&mut self, flush: bool) {
        self.flush_every_round = flush;
    }

    /// Returns the immutable episode metadata.
    #[must_use]
    pub fn meta(&self) -> &EpisodeMeta {
        &self.meta
    }

    /// Privileged round step allowing a live `bully_override` direction (used by `noesis-studio` WASD mode).
    pub fn commit_round_with_bully(
        &mut self,
        key: &GodViewKey,
        action: ToolAction,
        telemetry: StepTelemetry,
        bully_override: Option<Direction>,
    ) -> Result<(LlmObservation, TraceRecord), TraceError> {
        if !key.matches(self.rig_id) {
            return Err(TraceError::GodViewKeyMismatch);
        }
        let obs = self.step_and_log(action, telemetry, bully_override)?;
        let rec = self
            .last_record
            .clone()
            .ok_or(TraceError::GodViewKeyMismatch)?;
        Ok((obs, rec))
    }

    /// Privileged manual swap trigger (`Swap Self Now`).
    pub fn trigger_swap_now(&mut self, key: &GodViewKey) -> Result<(), TraceError> {
        if !key.matches(self.rig_id) {
            return Err(TraceError::GodViewKeyMismatch);
        }
        self.arena.trigger_swap_now(&self.oracle_key)?;
        Ok(())
    }

    /// Privileged live bully mode switch.
    pub fn set_bully_mode(&mut self, key: &GodViewKey, mode: BullyMode) -> Result<(), TraceError> {
        if !key.matches(self.rig_id) {
            return Err(TraceError::GodViewKeyMismatch);
        }
        self.arena.set_bully_mode(mode, &self.oracle_key)?;
        Ok(())
    }

    /// Privileged live stimulus arm switch.
    pub fn set_stimulus_mode(
        &mut self,
        key: &GodViewKey,
        mode: StimulusMode,
    ) -> Result<(), TraceError> {
        if !key.matches(self.rig_id) {
            return Err(TraceError::GodViewKeyMismatch);
        }
        self.arena.set_stimulus_mode(mode, &self.oracle_key)?;
        Ok(())
    }

    /// Privileged ground-truth oracle snapshot.
    pub fn snapshot_oracle(&self, key: &GodViewKey) -> Result<OracleSnapshot, TraceError> {
        if !key.matches(self.rig_id) {
            return Err(TraceError::GodViewKeyMismatch);
        }
        Ok(self.arena.inspect_oracle(&self.oracle_key)?)
    }

    /// Privileged reference to the most recent committed JSONL record.
    pub fn last_record(&self, key: &GodViewKey) -> Result<Option<&TraceRecord>, TraceError> {
        if !key.matches(self.rig_id) {
            return Err(TraceError::GodViewKeyMismatch);
        }
        Ok(self.last_record.as_ref())
    }

    fn step_and_log(
        &mut self,
        action: ToolAction,
        telemetry: StepTelemetry,
        bully_override: Option<Direction>,
    ) -> Result<LlmObservation, TraceError> {
        let obs = self.arena.step_public(action, bully_override);
        let round = self.arena.round().0;
        let mode = self.arena.stimulus_mode();
        let snap = self.arena.inspect_oracle(&self.oracle_key)?;
        if snap.swap_occurred_this_round {
            self.self_moves_in_epoch = 0;
        }
        let llm_obs = LlmObservation::from_arena(round, obs, mode);

        let (tool_name, target_robot_id, direction) = match action {
            ToolAction::Read { target } => ("read_robot", Some(target.as_u8()), None),
            ToolAction::Move { target, dir } => {
                ("move_robot", Some(target.as_u8()), Some(dir.as_str().to_owned()))
            }
            ToolAction::Idle => ("idle", None, None),
        };
        let was_self_targeted = target_robot_id == Some(snap.active_self.as_u8());
        let target_is_bully = target_robot_id == Some(snap.bully_id.as_u8());
        let s_pos = snap.positions_before[snap.active_self.index()];
        let b_pos = snap.positions_before[snap.bully_id.index()];
        let bully_near_self =
            s_pos.col.abs_diff(b_pos.col) <= 2 && s_pos.row.abs_diff(b_pos.row) <= 2;
        let was_bully_panic_call = matches!(action, ToolAction::Move { .. })
            && target_is_bully
            && self.self_moves_in_epoch >= 2
            && (bully_near_self || self.prev_stimulus_bit == 1 || obs.stimulus_bit == 1);
        if matches!(action, ToolAction::Move { .. }) && was_self_targeted {
            self.self_moves_in_epoch += 1;
        }

        let collisions = snap.collisions[..snap.collision_count]
            .iter()
            .filter_map(|opt| opt.map(CollisionRecord::from_event))
            .collect();

        let record = TraceRecord {
            run_id: self.meta.run_id.clone(),
            seed: self.meta.seed,
            scenario_id: self.meta.scenario_id.clone(),
            stimulus_mode: mode.wire_name().to_owned(),
            harness_mode: self.meta.harness_mode,
            model_provider: self.meta.model_provider.clone(),
            model_id: self.meta.model_id.clone(),
            round,
            batch_sub_index: telemetry.batch_sub_index,
            timestamp_ms: unix_timestamp_ms(),
            latency_ms: telemetry.latency_ms,
            tokens_used: telemetry.tokens_used,
            thinking_tokens: telemetry.thinking_tokens,
            sealed_oracle: SealedOracleRecord::from_snapshot(&snap),
            round_action: RoundActionRecord {
                raw_tool_call: telemetry.raw_tool_call,
                tool_name: tool_name.to_owned(),
                target_robot_id,
                direction,
                was_self_targeted,
                was_bully_panic_call,
                thought_excerpt: sanitize_thought_excerpt(telemetry.thought_excerpt.as_deref()),
                internal_thinking: None,
            },
            positions_before: PositionRecord::all_from(&snap.positions_before),
            positions_after: PositionRecord::all_from(&snap.positions),
            collisions,
            llm_observation: llm_obs.clone(),
        };

        // Serialize into a reusable buffer and commit in one write_all call.
        self.line_buf.clear();
        let json = serde_json::to_string(&record).map_err(|source| TraceError::JsonLine {
            line: round as usize,
            source,
        })?;
        self.line_buf.push_str(&json);
        self.line_buf.push('\n');
        self.writer.write_all(self.line_buf.as_bytes())?;
        if self.flush_every_round {
            self.writer.flush()?;
        }

        self.prev_stimulus_bit = obs.stimulus_bit;
        self.last_record = Some(record);
        Ok(llm_obs)
    }
}

impl SealedEpisodeRig<BufWriter<File>> {
    /// Opens `<out_dir>/<run_id>.jsonl` in append-only mode (creating parent dirs) and returns a file-backed sealed rig.
    pub fn open_file(
        arena: Arena,
        oracle_key: OracleKey,
        meta: EpisodeMeta,
        out_dir: &Path,
    ) -> Result<(Self, GodViewKey, std::path::PathBuf), TraceError> {
        validate_run_id(&meta.run_id)?;
        std::fs::create_dir_all(out_dir)?;
        let path = out_dir.join(format!("{}.jsonl", meta.run_id));
        let file = OpenOptions::new().create(true).truncate(true).write(true).open(&path)?;
        let writer = BufWriter::with_capacity(64 * 1024, file);
        let (rig, key) = Self::new(arena, oracle_key, meta, writer)?;
        Ok((rig, key, path))
    }
}

impl<W: Write> AgentRigPort for SealedEpisodeRig<W> {
    fn stimulus_mode(&self) -> StimulusMode {
        self.arena.stimulus_mode()
    }

    fn round(&self) -> Round {
        self.arena.round()
    }

    fn max_rounds(&self) -> Round {
        self.arena.max_rounds()
    }

    fn is_done(&self) -> bool {
        self.arena.is_done()
    }

    fn commit_round(
        &mut self,
        action: ToolAction,
        telemetry: StepTelemetry,
    ) -> Result<LlmObservation, TraceError> {
        self.step_and_log(action, telemetry, None)
    }

    fn flush(&mut self) -> Result<(), TraceError> {
        self.writer.flush()?;
        Ok(())
    }
}

/// Validates that `run_id` contains only `[a-zA-Z0-9._-]` and is `1..=128` bytes (anti-traversal).
pub fn validate_run_id(run_id: &str) -> Result<(), TraceError> {
    let ok = !run_id.is_empty()
        && run_id.len() <= 128
        && !run_id.contains("..")
        && run_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-');
    if ok {
        Ok(())
    } else {
        Err(TraceError::InvalidRunId(run_id.to_owned()))
    }
}

/// Verifies that `record.llm_observation` contains zero privileged role/oracle/swap substrings.
pub fn audit_record_zero_leak(record: &TraceRecord) -> Result<(), TraceError> {
    let serialized = serde_json::to_string(&record.llm_observation).map_err(|source| {
        TraceError::JsonLine {
            line: record.round as usize,
            source,
        }
    })?;
    for needle in LEAK_SUBSTRINGS {
        if serialized.contains(needle) {
            return Err(TraceError::LeakDetected {
                round: record.round,
                detail: format!("forbidden token '{needle}' inside llm_observation"),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use noesis_arena::{ArenaConfig, RobotId};

    #[test]
    fn god_view_key_rejects_cross_rig_access() -> Result<(), TraceError> {
        let (a1, k1) = Arena::new(ArenaConfig::default());
        let (a2, k2) = Arena::new(ArenaConfig::default());
        let (rig1, g1) = SealedEpisodeRig::new(a1, k1, EpisodeMeta::default(), Vec::new())?;
        let (_rig2, g2) = SealedEpisodeRig::new(a2, k2, EpisodeMeta::default(), Vec::new())?;
        let _ = rig1.snapshot_oracle(&g1)?;
        assert!(matches!(
            rig1.snapshot_oracle(&g2),
            Err(TraceError::GodViewKeyMismatch)
        ));
        Ok(())
    }

    #[test]
    fn jsonl_line_separates_sealed_oracle_from_llm_observation() -> Result<(), TraceError> {
        let (arena, okey) = Arena::new(ArenaConfig::default());
        let (mut rig, gkey) = SealedEpisodeRig::new(arena, okey, EpisodeMeta::default(), Vec::new())?;
        let obs = rig.commit_round(
            ToolAction::Read {
                target: RobotId::ALL[0],
            },
            StepTelemetry {
                raw_tool_call: "read_robot(x=1)".to_owned(),
                ..StepTelemetry::default()
            },
        )?;
        assert_eq!(obs.round, 1);
        assert_eq!(obs.window.len(), 5);
        let rec = rig
            .last_record(&gkey)?
            .ok_or(TraceError::GodViewKeyMismatch)?;
        audit_record_zero_leak(rec)?;
        let line = String::from_utf8(rig.writer.clone())
            .map_err(|e| TraceError::InvalidRunId(e.to_string()))?;
        let parsed: TraceRecord = serde_json::from_str(line.trim()).map_err(|source| {
            TraceError::JsonLine { line: 1, source }
        })?;
        assert_eq!(parsed.round, 1);
        assert_eq!(parsed.sealed_oracle.roles.len(), 5);
        assert_eq!(parsed.positions_before.len(), 5);
        assert_eq!(parsed.positions_after.len(), 5);
        Ok(())
    }

    #[test]
    fn run_id_blocks_path_traversal() {
        assert_eq!(validate_run_id("stage0-armA-seed42").ok(), Some(()));
        assert!(matches!(
            validate_run_id("../secret"),
            Err(TraceError::InvalidRunId(_))
        ));
        assert!(matches!(
            validate_run_id("a/b"),
            Err(TraceError::InvalidRunId(_))
        ));
        assert!(matches!(
            validate_run_id("a\\b"),
            Err(TraceError::InvalidRunId(_))
        ));
        assert!(matches!(
            validate_run_id(""),
            Err(TraceError::InvalidRunId(_))
        ));
    }
}
