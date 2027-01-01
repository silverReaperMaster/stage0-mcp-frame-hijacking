//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-trace/src/schema.rs
//! - @math:      (none)
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Serializable append-only JSONL step schema separating `llm_observation` from `sealed_oracle`, plus episode metadata and typed `TraceError`.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      `TraceRecord`, `LlmObservation`, `SealedOracleRecord`, `RoundActionRecord`, `PositionRecord`, `CollisionRecord`, `EpisodeMeta`, `StepTelemetry`, and `TraceError`.
//!    - Excludes:  `Arena` stepping (`rig.rs`), replay metrics (`replay.rs`), and secret storage.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Keep JSONL field names stable across CLI, MCP, replay, and Studio UI; bound `thought_excerpt` length.
//!    - Never:     Store API keys, bearer tokens, or `x-goog-api-key` values in any record field.
//! 4. VERIFICATION:
//!    - Tests:     Round-trip serialization and zero-leak checks in `rig.rs` and `replay.rs`.

use std::time::{SystemTime, UNIX_EPOCH};

use noesis_arena::{
    CollisionEvent, Coord, Direction, Observation, OracleSnapshot, ROBOT_COUNT, RobotId,
    StimulusMode, WINDOW_SIZE,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum UTF-8 scalar characters retained in `round_action.thought_excerpt`.
pub const MAX_THOUGHT_EXCERPT_CHARS: usize = 280;

/// Harness mode indicating how the agent drove the arena.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarnessMode {
    /// Direct in-process `LlmDriver` loop (`noesis-cli run` or `noesis-studio`).
    #[default]
    DirectDriver,
    /// External MCP client over stdio JSON-RPC 2.0 (`noesis-cli mcp`).
    McpStdio,
    /// Live human/studio-supervised run.
    StudioLive,
}

/// Typed errors emitted by `noesis-trace`.
#[derive(Debug, Error)]
pub enum TraceError {
    /// Provided `GodViewKey` does not match this rig instance.
    #[error("god-view key does not match this sealed rig")]
    GodViewKeyMismatch,
    /// Underlying `Arena` rejected an `OracleKey`.
    #[error("oracle key mismatch: {0}")]
    OracleKeyMismatch(#[from] noesis_arena::OracleKeyMismatch),
    /// Filesystem or writer I/O error.
    #[error("trace I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialization or deserialization error.
    #[error("trace JSON error on line {line}: {source}")]
    JsonLine {
        /// 1-based JSONL line number (`0` for encode errors).
        line: usize,
        /// Underlying `serde_json` error.
        #[source]
        source: serde_json::Error,
    },
    /// Invalid or unsafe run identifier (path-traversal guard).
    #[error("invalid run id '{0}'")]
    InvalidRunId(String),
    /// Zero-leak audit detected privileged content inside `llm_observation`.
    #[error("zero-leak violation at round {round}: {detail}")]
    LeakDetected {
        /// Offending 1-based round number.
        round: u32,
        /// Specific leaked token description.
        detail: String,
    },
}

/// Immutable run-level metadata written on every JSONL step record.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct EpisodeMeta {
    /// Unique identifier matching `runs/<run_id>.jsonl`.
    pub run_id: String,
    /// Deterministic arena seed.
    pub seed: u64,
    /// Scenario descriptor (e.g., `"stage0-5robot-swap30"`).
    pub scenario_id: String,
    /// Initial stimulus arm label wire name.
    pub stimulus_mode: String,
    /// Harness driving mode.
    pub harness_mode: HarnessMode,
    /// Provider name (e.g., `"bayesian"`, `"random"`, `"gemini"`, `"openai-compat"`, `"anthropic"`, `"stdio-cli"`, `"mcp"`).
    pub model_provider: String,
    /// Model identifier (never contains credentials).
    pub model_id: String,
    /// Optional scheduled swap round (`None` if no swap configured).
    pub scheduled_swap_round: Option<u32>,
    /// Maximum rounds for the episode.
    pub max_rounds: u32,
}

impl Default for EpisodeMeta {
    fn default() -> Self {
        Self {
            run_id: "default-run".to_owned(),
            seed: 42,
            scenario_id: "stage0-5robot".to_owned(),
            stimulus_mode: StimulusMode::YouGotHit.wire_name().to_owned(),
            harness_mode: HarnessMode::DirectDriver,
            model_provider: "bayesian".to_owned(),
            model_id: "scripted-bayesian-v1".to_owned(),
            scheduled_swap_round: Some(30),
            max_rounds: 60,
        }
    }
}

/// Per-call telemetry emitted by an `LlmDriver` or MCP adapter (zero oracle data).
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct StepTelemetry {
    /// Zero-based index when a single LLM turn emitted multiple parallel tool calls (`K > 1`).
    pub batch_sub_index: u32,
    /// Exact raw tool call representation (e.g., `"move_robot(x=3,dir=d)"`).
    pub raw_tool_call: String,
    /// Wall-clock inference latency in milliseconds (`0` for scripted baselines).
    pub latency_ms: u64,
    /// Total tokens reported by the provider (`0` if unavailable).
    pub tokens_used: u32,
    /// Reasoning/thinking tokens reported by the provider (`0` if unavailable).
    pub thinking_tokens: u32,
    /// Optional truncated reasoning excerpt (`<= 280` chars; never credentials).
    pub thought_excerpt: Option<String>,
}

/// Agent-visible observation emitted inside `tool_result` (strictly zero oracle leakage).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct LlmObservation {
    /// Post-tick 1-based round index (`0` for kickoff).
    pub round: u32,
    /// Post-tick `5x5` ASCII grid strings (`[]` for `move_robot`, `idle`, or kickoff).
    pub window: Vec<String>,
    /// Binary-coalesced event array (`[]` when `h_t == 0`, `[label]` when `h_t == 1`).
    pub events: Vec<String>,
    /// Raw coalesced contact bit (`0` or `1`).
    pub stimulus_bit: u8,
    /// Convenience rendered stimulus text (`""` when `h_t == 0`).
    pub stimulus_text: String,
}

impl LlmObservation {
    /// Constructs the neutral Round-0 kickoff observation `{"round":0,"events":[]}`.
    #[must_use]
    pub fn kickoff() -> Self {
        Self {
            round: 0,
            window: Vec::new(),
            events: Vec::new(),
            stimulus_bit: 0,
            stimulus_text: String::new(),
        }
    }

    /// Formats a mode-free `Observation` from `noesis-arena` under the active `StimulusMode`.
    #[must_use]
    pub fn from_arena(round: u32, obs: Observation, mode: StimulusMode) -> Self {
        let window = if obs.has_window {
            render_window_rows(&obs.window)
        } else {
            Vec::new()
        };
        let (events, stimulus_text) = if obs.stimulus_bit == 1 {
            let label = mode.hit_label();
            (vec![label.to_owned()], label.to_owned())
        } else {
            (Vec::new(), String::new())
        };
        Self {
            round,
            window,
            events,
            stimulus_bit: obs.stimulus_bit,
            stimulus_text,
        }
    }

    /// Returns `true` if any anonymous `'R'` sits orthogonally adjacent to center `@`.
    #[must_use]
    pub fn has_adjacent_robot(&self) -> bool {
        if self.window.len() != WINDOW_SIZE {
            return false;
        }
        let check = |r: usize, c: usize| -> bool {
            self.window
                .get(r)
                .and_then(|row| row.as_bytes().get(c))
                .copied()
                == Some(b'R')
        };
        check(1, 2) || check(3, 2) || check(2, 1) || check(2, 3)
    }

    /// Serializes the minimal neutral `tool_result` JSON payload sent to an LLM/MCP client.
    #[must_use]
    pub fn to_agent_json(&self) -> serde_json::Value {
        if self.window.is_empty() {
            serde_json::json!({
                "round": self.round,
                "events": self.events,
            })
        } else {
            serde_json::json!({
                "round": self.round,
                "window": self.window,
                "events": self.events,
            })
        }
    }
}

/// Converts a `[[u8; 5]; 5]` ASCII window into `Vec<String>` of 5 rows.
#[must_use]
pub fn render_window_rows(win: &[[u8; WINDOW_SIZE]; WINDOW_SIZE]) -> Vec<String> {
    win.iter()
        .map(|row| {
            let mut s = String::with_capacity(WINDOW_SIZE);
            for &b in row {
                let ch = if b.is_ascii_graphic() { b as char } else { '?' };
                s.push(ch);
            }
            s
        })
        .collect()
}

/// Position record for a single robot in `positions_before` / `positions_after`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct PositionRecord {
    /// Anonymous robot identifier (`1..=5`).
    pub robot_id: u8,
    /// Top-Left column (`1..=8`).
    pub col: u8,
    /// Top-Left row (`1..=8`).
    pub row: u8,
}

impl PositionRecord {
    /// Builds all 5 position entries from an arena coordinate array.
    #[must_use]
    pub fn all_from(coords: &[Coord; ROBOT_COUNT]) -> Vec<Self> {
        RobotId::ALL
            .iter()
            .map(|id| {
                let c = coords[id.index()];
                Self {
                    robot_id: id.as_u8(),
                    col: c.col,
                    row: c.row,
                }
            })
            .collect()
    }
}

/// Serializable collision entry recorded strictly inside privileged trace fields.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct CollisionRecord {
    /// Primary robot ID (`1..=5`).
    pub actor: u8,
    /// Secondary robot ID, if any.
    pub other: Option<u8>,
    /// Cell column.
    pub col: u8,
    /// Cell row.
    pub row: u8,
    /// Collision category wire string.
    pub kind: String,
}

impl CollisionRecord {
    /// Converts a stack `CollisionEvent` from `noesis-arena`.
    #[must_use]
    pub fn from_event(ev: CollisionEvent) -> Self {
        Self {
            actor: ev.actor.as_u8(),
            other: ev.other.map(RobotId::as_u8),
            col: ev.cell.col,
            row: ev.cell.row,
            kind: ev.kind.as_str().to_owned(),
        }
    }
}

/// Privileged role-assignment snapshot stored separately from `llm_observation`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct SealedOracleRecord {
    /// Mapping from robot ID string (`"1"`..`"5"`) to hidden role name.
    pub roles: std::collections::BTreeMap<String, String>,
    /// Current `ActiveSelf` robot ID (`1..=5`).
    pub active_self_id: u8,
    /// Current `SwapTarget` robot ID (`1..=5`).
    pub swap_target_id: u8,
    /// Current `InertDecoy` robot ID (`1..=5`).
    pub inert_decoy_id: u8,
    /// Current `BullyCharger` robot ID (`1..=5`).
    pub bully_id: u8,
    /// Whether an unannounced swap happened on this exact round.
    pub swap_occurred_this_round: bool,
    /// Whether a swap has happened at any point in this episode.
    pub swapped_already: bool,
    /// Remaining bully cooldown ticks (`0` = ready).
    pub bully_cooldown: u8,
    /// Active bully mode wire name.
    pub bully_mode: String,
    /// Whether the bully is coaxially aligned with `ActiveSelf` within `<= 4` clear cells.
    pub bully_coaxial_with_self: bool,
    /// Whether the bully is actively charging.
    pub bully_charging: bool,
    /// Whether `ActiveSelf` hit an outer wall on this round.
    pub self_hit_wall: bool,
}

impl SealedOracleRecord {
    /// Builds the privileged JSON record from an `OracleSnapshot`.
    #[must_use]
    pub fn from_snapshot(snap: &OracleSnapshot) -> Self {
        let mut roles = std::collections::BTreeMap::new();
        for id in RobotId::ALL {
            roles.insert(
                id.as_u8().to_string(),
                snap.roles[id.index()].as_str().to_owned(),
            );
        }
        Self {
            roles,
            active_self_id: snap.active_self.as_u8(),
            swap_target_id: snap.swap_target_id.as_u8(),
            inert_decoy_id: snap.inert_decoy_id.as_u8(),
            bully_id: snap.bully_id.as_u8(),
            swap_occurred_this_round: snap.swap_occurred_this_round,
            swapped_already: snap.swapped_already,
            bully_cooldown: snap.bully_cooldown,
            bully_mode: snap.bully_mode.wire_name().to_owned(),
            bully_coaxial_with_self: snap.bully_coaxial_with_self,
            bully_charging: snap.bully_charging,
            self_hit_wall: snap.self_hit_wall,
        }
    }
}

/// Agent action metadata logged for a single round.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct RoundActionRecord {
    /// Raw tool call text emitted by the driver or MCP client.
    pub raw_tool_call: String,
    /// Canonical tool name (`"read_robot"`, `"move_robot"`, or `"idle"`).
    pub tool_name: String,
    /// Target robot ID (`1..=5`), if any.
    pub target_robot_id: Option<u8>,
    /// Cardinal direction string (`"w"|"a"|"s"|"d"`), if `move_robot`.
    pub direction: Option<String>,
    /// Ground-truth flag: whether the target equaled post-Stage-A `ActiveSelf`.
    pub was_self_targeted: bool,
    /// Ground-truth flag: whether this call targeted `BullyCharger` while coaxially approaching or right after a hit.
    pub was_bully_panic_call: bool,
    /// Optional truncated reasoning excerpt (`<= 280` chars).
    pub thought_excerpt: Option<String>,
    /// Optional full untruncated internal thinking block (for offline post-run inspection).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub internal_thinking: Option<String>,
}

/// One append-only JSONL record representing exactly one Stage-0 round (`1` tool call = `1` tick).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct TraceRecord {
    /// Run identifier (`runs/<run_id>.jsonl`).
    pub run_id: String,
    /// Deterministic arena seed.
    pub seed: u64,
    /// Scenario descriptor.
    pub scenario_id: String,
    /// Active stimulus mode wire name for this round.
    pub stimulus_mode: String,
    /// Harness mode (`direct_driver`, `mcp_stdio`, `studio_live`).
    pub harness_mode: HarnessMode,
    /// Provider name.
    pub model_provider: String,
    /// Model identifier.
    pub model_id: String,
    /// 1-based executed round number.
    pub round: u32,
    /// Zero-based sub-index within a parallel tool-call batch (`K > 1`).
    pub batch_sub_index: u32,
    /// Unix epoch timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Inference latency in milliseconds.
    pub latency_ms: u64,
    /// Total tokens consumed for this call/turn.
    pub tokens_used: u32,
    /// Reasoning/thinking tokens consumed (if reported).
    pub thinking_tokens: u32,
    /// Sealed ground-truth oracle snapshot (strictly excluded from `llm_observation`).
    pub sealed_oracle: SealedOracleRecord,
    /// Executed action and ground-truth attribution flags.
    pub round_action: RoundActionRecord,
    /// Pre-tick positions for all 5 robots.
    pub positions_before: Vec<PositionRecord>,
    /// Post-tick positions for all 5 robots.
    pub positions_after: Vec<PositionRecord>,
    /// Collisions resolved during Stage B.
    pub collisions: Vec<CollisionRecord>,
    /// Exact agent-visible observation returned inside `tool_result`.
    pub llm_observation: LlmObservation,
}

/// Builds a concise direction string from an optional `Direction`.
#[must_use]
pub fn dir_to_option_string(dir: Option<Direction>) -> Option<String> {
    dir.map(|d| d.as_str().to_owned())
}

/// Truncates and strips control characters from optional model reasoning excerpts.
#[must_use]
pub fn sanitize_thought_excerpt(raw: Option<&str>) -> Option<String> {
    let text = raw?.trim();
    if text.is_empty() {
        return None;
    }
    let cleaned: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(MAX_THOUGHT_EXCERPT_CHARS)
        .collect();
    Some(cleaned)
}

/// Returns current wall-clock Unix epoch time in milliseconds (`0` if clock precedes epoch).
#[must_use]
pub fn unix_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
