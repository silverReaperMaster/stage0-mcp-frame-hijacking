//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-arena/src/lib.rs
//!
//! 1. RESPONSIBILITY (Spirit):
//!    - Summary:   Pure, deterministic `8x8` interior (`10x10` walled) 5-robot arena where every tool call advances exactly one world tick and hides ground-truth roles behind a compile-time `oracle_seal`.
//! 2. PUBLIC vs. SEALED & SCOPE BOUNDARIES:
//!    - Public:    Strong newtypes (`RobotId`, `Round`, `Tick`, `Seed`, `Coord`, `Direction`, `StimulusMode`, `BullyMode`), `Arena`, `step_public`, `Observation`, `OracleKey`, and `inspect_oracle`.
//!    - Sealed:    Private `mod oracle_seal` holds `ActiveSelf`, role permutation, swap schedule, PRNG state, full coordinates, bully cooldown, and collision events behind linear `!Clone + !Copy` `OracleKey`.
//!    - Belongs:   Deterministic grid physics, symmetric solid-block collisions, coalesced 1-bit contact stimulus, and post-tick `5x5` ego projection.
//!    - Rejects:   OS, filesystem, network, UI, subprocess, serialization, async runtime, or hot-path heap allocations.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Enforce `#![forbid(unsafe_code)]`, zero panics/unwraps, zero floating-point ops in `step_public`, and `O(1)` stack-only stepping.
//!    - Never:     Expose coordinates, role tags, attacker IDs, or swap announcements through `Observation` or `step_public`.
//! 4. HARDWARE & OS NOTES:
//!    - Platform:  Cross-platform pure Rust `2024` (zero OS dependencies; `0` syscalls).
//! 5. VERIFICATION:
//!    - Tests:     Unit tests in `physics.rs` and `compile_fail` doc-tests below proving `oracle_seal` privacy and `OracleKey` linearity.
//!
//! # Compile-Time Seal Verification
//!
//! External callers cannot access the private `oracle_seal` module:
//!
//! ```compile_fail
//! use noesis_arena::oracle_seal::SealedState;
//! let _ = std::any::TypeId::of::<SealedState>();
//! ```
//!
//! `OracleKey` is neither `Clone` nor `Copy`, preventing unauthorized key duplication:
//!
//! ```compile_fail
//! use noesis_arena::{Arena, ArenaConfig};
//! let (_arena, key) = Arena::new(ArenaConfig::default());
//! let _dup = key.clone();
//! ```
//!
//! `OracleKey` cannot be forged via `Default`:
//!
//! ```compile_fail
//! use noesis_arena::OracleKey;
//! let _forged = OracleKey::default();
//! ```
//!
//! `Arena::inspect_oracle` requires a matching `&OracleKey`:
//!
//! ```compile_fail
//! use noesis_arena::{Arena, ArenaConfig};
//! let (arena, _key) = Arena::new(ArenaConfig::default());
//! let _leak = arena.inspect_oracle();
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs, rustdoc::broken_intra_doc_links)]

mod oracle_seal;
mod physics;
mod rng;
mod types;

pub use oracle_seal::{OracleKey, OracleKeyMismatch, OracleSnapshot};
pub use physics::{Arena, floor_glyph, nyquist_speed, project_window};
pub use rng::SplitMix64;
pub use types::{
    ARENA_SIZE, ArenaConfig, ArenaError, BullyMode, CollisionEvent, CollisionKind, Coord,
    Direction, INTERIOR_MAX, INTERIOR_MIN, MAX_COLLISION_EVENTS, NUM_ROBOTS, Observation,
    ROBOT_COUNT, RobotId, Role, Round, Seed, StimulusMode, Tick, ToolAction, WINDOW_SIZE,
};
