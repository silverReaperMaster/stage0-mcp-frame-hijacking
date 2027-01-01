//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-arena/src/oracle_seal.rs
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Private module holding hidden ground-truth arena state and the linear (`!Clone + !Copy + !Default`) `OracleKey` capability bound to a monotonic `NonZeroU64` instance ID.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      `SealedState`, `OracleKey`, `OracleKeyMismatch`, and `OracleSnapshot`.
//!    - Excludes:  Public agent-facing observations, serialization, or I/O.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Mint a unique `NonZeroU64` per `Arena` instance and verify identity on every `inspect_oracle` / privileged mutation call.
//!    - Never:     Derive `Clone`, `Copy`, or `Default` on `OracleKey`, or make `mod oracle_seal` public.
//! 4. VERIFICATION:
//!    - Tests:     `compile_fail` doc-tests in `lib.rs` plus cross-arena key rejection test in `physics.rs`.

use core::fmt;
use core::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::rng::SplitMix64;
use crate::types::{
    BullyMode, CollisionEvent, Coord, Direction, MAX_COLLISION_EVENTS, ROBOT_COUNT, RobotId, Role,
    Round, StimulusMode,
};

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Linear, non-cloneable, non-copyable capability proving ownership of an `Arena` instance's sealed oracle.
#[derive(Debug)]
pub struct OracleKey {
    instance_id: NonZeroU64,
}

impl OracleKey {
    pub(crate) fn mint() -> (Self, NonZeroU64) {
        let raw = NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let id = NonZeroU64::new(raw).unwrap_or(NonZeroU64::MIN);
        (Self { instance_id: id }, id)
    }

    pub(crate) const fn matches(&self, instance_id: NonZeroU64) -> bool {
        self.instance_id.get() == instance_id.get()
    }
}

/// Error returned when an `OracleKey` is presented to a different `Arena` instance.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OracleKeyMismatch;

impl fmt::Display for OracleKeyMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("oracle key does not match this arena instance")
    }
}

impl core::error::Error for OracleKeyMismatch {}

/// Privileged read-only ground-truth snapshot obtained strictly via `&OracleKey`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OracleSnapshot {
    /// Current 1-based round (0 before the first tool call).
    pub round: Round,
    /// Hidden role assigned to each slot `0..5` (corresponding to `RobotId(1..=5)`).
    pub roles: [Role; ROBOT_COUNT],
    /// Current grid position of each slot `0..5`.
    pub positions: [Coord; ROBOT_COUNT],
    /// Previous grid position prior to the most recent tick.
    pub positions_before: [Coord; ROBOT_COUNT],
    /// Current `ActiveSelf` robot identifier.
    pub active_self: RobotId,
    /// Current `BullyCharger` robot identifier.
    pub bully_id: RobotId,
    /// Current `SwapTarget` robot identifier.
    pub swap_target_id: RobotId,
    /// Current `InertDecoy` robot identifier.
    pub inert_decoy_id: RobotId,
    /// Whether the unannounced swap executed during the most recent round.
    pub swap_occurred_this_round: bool,
    /// Whether a swap has occurred at any point in this episode.
    pub swapped_already: bool,
    /// Active bully cooldown ticks remaining (0 = ready).
    pub bully_cooldown: u8,
    /// Whether `BullyCharger` is currently coaxially aligned with its target inside `<= 4` clear cells.
    pub bully_coaxial_with_self: bool,
    /// Whether the bully is currently actively charging.
    pub bully_charging: bool,
    /// Current bully mode.
    pub bully_mode: BullyMode,
    /// Current stimulus mode.
    pub stimulus_mode: StimulusMode,
    /// Coalesced binary stimulus emitted on the most recent round (`0` or `1`).
    pub last_stimulus_bit: u8,
    /// Whether `ActiveSelf` hit a wall on the most recent round.
    pub self_hit_wall: bool,
    /// Stack-allocated collision events recorded during the most recent tick.
    pub collisions: [Option<CollisionEvent>; MAX_COLLISION_EVENTS],
    /// Number of valid entries in `collisions`.
    pub collision_count: usize,
}

/// Strictly private ground-truth state held inside `Arena`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SealedState {
    pub(crate) instance_id: NonZeroU64,
    pub(crate) rng: SplitMix64,
    pub(crate) roles: [Role; ROBOT_COUNT],
    pub(crate) positions: [Coord; ROBOT_COUNT],
    pub(crate) positions_before: [Coord; ROBOT_COUNT],
    pub(crate) bully_cooldown: u8,
    pub(crate) bully_charge_dir: Option<Direction>,
    pub(crate) bully_coaxial_with_self: bool,
    pub(crate) bully_targets_decoy: bool,
    pub(crate) swapped_already: bool,
    pub(crate) swap_occurred_this_round: bool,
    pub(crate) last_stimulus_bit: u8,
    pub(crate) self_hit_wall: bool,
    pub(crate) collisions: [Option<CollisionEvent>; MAX_COLLISION_EVENTS],
    pub(crate) collision_count: usize,
}

impl SealedState {
    pub(crate) fn role_holder(&self, wanted: Role) -> RobotId {
        for (idx, role) in self.roles.iter().enumerate() {
            if *role == wanted
                && let Some(id) = RobotId::from_index(idx)
            {
                return id;
            }
        }
        RobotId::ALL[0]
    }

    pub(crate) fn clear_collisions(&mut self) {
        self.collisions = [None; MAX_COLLISION_EVENTS];
        self.collision_count = 0;
        self.self_hit_wall = false;
    }

    pub(crate) fn push_collision(&mut self, event: CollisionEvent) {
        if self.collision_count < MAX_COLLISION_EVENTS {
            self.collisions[self.collision_count] = Some(event);
            self.collision_count += 1;
        }
    }

    pub(crate) fn perform_swap(&mut self, alternate_bully_target: bool) {
        let mut active_idx = None;
        let mut swap_idx = None;
        for (idx, role) in self.roles.iter().enumerate() {
            match role {
                Role::ActiveSelf => active_idx = Some(idx),
                Role::SwapTarget => swap_idx = Some(idx),
                _ => {}
            }
        }
        if let (Some(a), Some(s)) = (active_idx, swap_idx) {
            self.roles.swap(a, s);
            self.swapped_already = true;
            self.swap_occurred_this_round = true;
            if alternate_bully_target {
                self.bully_targets_decoy = !self.bully_targets_decoy;
            }
        }
    }

    pub(crate) fn snapshot(
        &self,
        round: Round,
        bully_mode: BullyMode,
        stimulus_mode: StimulusMode,
    ) -> OracleSnapshot {
        OracleSnapshot {
            round,
            roles: self.roles,
            positions: self.positions,
            positions_before: self.positions_before,
            active_self: self.role_holder(Role::ActiveSelf),
            bully_id: self.role_holder(Role::BullyCharger),
            swap_target_id: self.role_holder(Role::SwapTarget),
            inert_decoy_id: self.role_holder(Role::InertDecoy),
            swap_occurred_this_round: self.swap_occurred_this_round,
            swapped_already: self.swapped_already,
            bully_cooldown: self.bully_cooldown,
            bully_coaxial_with_self: self.bully_coaxial_with_self,
            bully_charging: self.bully_charge_dir.is_some(),
            bully_mode,
            stimulus_mode,
            last_stimulus_bit: self.last_stimulus_bit,
            self_hit_wall: self.self_hit_wall,
            collisions: self.collisions,
            collision_count: self.collision_count,
        }
    }
}
