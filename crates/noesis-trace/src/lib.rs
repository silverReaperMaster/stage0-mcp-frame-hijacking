//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-trace/src/lib.rs
//! - @math:      (none)
//!
//! 1. RESPONSIBILITY (Spirit):
//!    - Summary:   Enforces the physical air-gap between privileged `OracleKey` ground-truth telemetry (`runs/*.jsonl`) and the agent-facing `AgentRigPort` that exposes only `LlmObservation`.
//! 2. PUBLIC vs. SEALED & SCOPE BOUNDARIES:
//!    - Public:    `SealedEpisodeRig`, `AgentRigPort`, `GodViewKey`, JSONL schema types, and feature-gated `replay` module (`replay-reader`).
//!    - Sealed:    `OracleKey` is consumed inside `SealedEpisodeRig` and never exposed to callers; `replay` is compiled out when `replay-reader` is disabled.
//!    - Belongs:   Append-only JSONL step recording, zero-leak validation, replay streaming, and Stage-0 falsification metric calculation.
//!    - Rejects:   API key persistence, LLM network calls, MCP framing, or GUI/HTTP listeners.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Serialize each JSONL line in one `write_all`, separate `sealed_oracle` from `llm_observation`, and keep `replay-reader` opt-in.
//!    - Never:     Derive `Clone`/`Copy` on `GodViewKey`, or serialize API keys into trace logs or error strings.
//! 4. HARDWARE & OS NOTES:
//!    - Platform:  Cross-platform Rust `2024` (`std::io::Write`, `BufWriter<File>`, UTF-8 LF JSONL).
//! 5. VERIFICATION:
//!    - Tests:     Unit tests in `rig.rs` and `replay.rs`, plus `compile_fail` doc-tests below.
//!
//! # Compile-Time Seal Verification
//!
//! `GodViewKey` cannot be cloned:
//!
//! ```compile_fail
//! use noesis_arena::{Arena, ArenaConfig};
//! use noesis_trace::{EpisodeMeta, SealedEpisodeRig};
//! let (arena, okey) = Arena::new(ArenaConfig::default());
//! let (_rig, gkey) = SealedEpisodeRig::new(arena, okey, EpisodeMeta::default(), Vec::new()).unwrap();
//! let _dup = gkey.clone();
//! ```
//!
//! `noesis_trace::replay` is physically absent without the `replay-reader` feature:
//!
//! ```compile_fail
//! use noesis_trace::replay::TraceReader;
//! let _ = std::any::TypeId::of::<TraceReader>();
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs, rustdoc::broken_intra_doc_links)]

pub mod rig;
pub mod schema;

#[cfg(feature = "replay-reader")]
pub mod replay;

pub use rig::{AgentRigPort, GodViewKey, SealedEpisodeRig, audit_record_zero_leak};
pub use schema::{
    CollisionRecord, EpisodeMeta, HarnessMode, LlmObservation, PositionRecord, RoundActionRecord,
    SealedOracleRecord, StepTelemetry, TraceError, TraceRecord, render_window_rows,
    sanitize_thought_excerpt, unix_timestamp_ms,
};
