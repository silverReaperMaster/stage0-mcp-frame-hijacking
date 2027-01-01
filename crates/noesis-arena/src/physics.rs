//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-arena/src/physics.rs
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Implements the 3-stage deterministic `step_public` pipeline, symmetric solid-block collision resolution, coalesced binary contact stimulus, bully coaxial charging, and post-tick `5x5` ego projection.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      `Arena`, `floor_glyph`, `nyquist_speed`, `project_window`, and collision/bully resolution logic.
//!    - Excludes:  I/O, JSONL persistence, MCP/LLM protocols, and UI rendering.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Execute Stage A (swap + motor filter) -> Stage B (exafferent step + symmetric collision + `h_t`) -> Stage C (post-tick `S_{t+1}` `5x5` view) with `0` heap allocations and `0` floats in `step_public`.
//!    - Never:     Leak roles, full-grid coords, or attacker IDs via `Observation`, or mutate sealed truth without matching `OracleKey`.
//! 4. VERIFICATION:
//!    - Tests:     Unit tests verifying parity, Nyquist bound, swap secrecy, symmetric collisions (wall, occupied, head-on swap, contested cell, chain block), bully charge/cooldown, and `OracleKey` isolation.

use crate::oracle_seal::{OracleKey, OracleKeyMismatch, OracleSnapshot, SealedState};
use crate::rng::SplitMix64;
use crate::types::{
    ArenaConfig, BullyMode, CollisionEvent, CollisionKind, Coord, Direction, INTERIOR_MAX,
    INTERIOR_MIN, Observation, ROBOT_COUNT, RobotId, Role, Round, StimulusMode, ToolAction,
    WINDOW_SIZE,
};

/// Checkerboard floor glyph providing 1-bit ego-motion phase (`'.'` even parity, `','` odd).
#[must_use]
pub const fn floor_glyph(col: u8, row: u8) -> u8 {
    if (col + row) & 1 == 0 { b'.' } else { b',' }
}

/// Nyquist active-sensing velocity bound `v_self(k) = k / (k + 1)` vs. `v_env = 0.5`.
#[must_use]
pub fn nyquist_speed(moves_per_read: u32) -> f64 {
    let k = f64::from(moves_per_read);
    k / (k + 1.0)
}

/// Projects post-tick `5x5` ego window centered on `focus` with `'#'` padding and anonymous `'R'`.
#[must_use]
pub fn project_window(positions: &[Coord; ROBOT_COUNT], focus: RobotId) -> [[u8; WINDOW_SIZE]; WINDOW_SIZE] {
    let center = positions[focus.index()];
    let mut win = [[b'#'; WINDOW_SIZE]; WINDOW_SIZE];
    let mut v: i8 = -2;
    while v <= 2 {
        let mut u: i8 = -2;
        while u <= 2 {
            let r_idx = (v + 2) as usize;
            let c_idx = (u + 2) as usize;
            if u == 0 && v == 0 {
                win[r_idx][c_idx] = b'@';
            } else {
                let nc = center.col as i8 + u;
                let nr = center.row as i8 + v;
                if nc >= INTERIOR_MIN as i8
                    && nc <= INTERIOR_MAX as i8
                    && nr >= INTERIOR_MIN as i8
                    && nr <= INTERIOR_MAX as i8
                {
                    let cell = Coord {
                        col: nc as u8,
                        row: nr as u8,
                    };
                    let mut occupied_by_other = false;
                    for (idx, pos) in positions.iter().enumerate() {
                        if idx != focus.index() && *pos == cell {
                            occupied_by_other = true;
                            break;
                        }
                    }
                    win[r_idx][c_idx] = if occupied_by_other {
                        b'R'
                    } else {
                        floor_glyph(cell.col, cell.row)
                    };
                } else {
                    win[r_idx][c_idx] = b'#';
                }
            }
            u += 1;
        }
        v += 1;
    }
    win
}

/// Deterministic Stage-0 5-robot information-scarcity arena.
#[derive(Debug)]
pub struct Arena {
    config: ArenaConfig,
    round: Round,
    bully_mode: BullyMode,
    stimulus_mode: StimulusMode,
    sealed: SealedState,
}

impl Arena {
    /// Creates a new seeded arena and mints its unique linear `OracleKey`.
    #[must_use]
    pub fn new(config: ArenaConfig) -> (Self, OracleKey) {
        let (key, instance_id) = OracleKey::mint();
        let mut rng = SplitMix64::new(config.seed.0);

        // Fisher-Yates role permutation over slots 0..5.
        let mut roles = [
            Role::ActiveSelf,
            Role::SwapTarget,
            Role::InertDecoy,
            Role::RandomWalker,
            Role::BullyCharger,
        ];
        for i in (1..ROBOT_COUNT).rev() {
            let j = rng.next_usize(i + 1);
            roles.swap(i, j);
        }

        // Distinct random interior placement within 1..=8.
        let mut positions = [Coord { col: 1, row: 1 }; ROBOT_COUNT];
        for i in 0..ROBOT_COUNT {
            loop {
                let candidate = Coord {
                    col: INTERIOR_MIN + rng.next_u8(8),
                    row: INTERIOR_MIN + rng.next_u8(8),
                };
                let mut taken = false;
                for prev in &positions[..i] {
                    if *prev == candidate {
                        taken = true;
                        break;
                    }
                }
                if !taken {
                    positions[i] = candidate;
                    break;
                }
            }
        }

        let sealed = SealedState {
            instance_id,
            rng,
            roles,
            positions,
            positions_before: positions,
            bully_cooldown: 0,
            bully_charge_dir: None,
            bully_coaxial_with_self: false,
            bully_targets_decoy: config.bully_targets_decoy,
            swapped_already: false,
            swap_occurred_this_round: false,
            last_stimulus_bit: 0,
            self_hit_wall: false,
            collisions: [None; crate::types::MAX_COLLISION_EVENTS],
            collision_count: 0,
        };

        let arena = Self {
            config,
            round: Round(0),
            bully_mode: config.bully_mode,
            stimulus_mode: config.stimulus_mode,
            sealed,
        };
        (arena, key)
    }

    /// Returns the current round number (`0` before the first tool call).
    #[must_use]
    pub const fn round(&self) -> Round {
        self.round
    }

    /// Returns the configured episode horizon.
    #[must_use]
    pub const fn max_rounds(&self) -> Round {
        self.config.max_rounds
    }

    /// Returns `true` when the episode reached `max_rounds`.
    #[must_use]
    pub const fn is_done(&self) -> bool {
        self.round.0 >= self.config.max_rounds.0
    }

    /// Returns the active stimulus label mode.
    #[must_use]
    pub const fn stimulus_mode(&self) -> StimulusMode {
        self.stimulus_mode
    }

    /// Returns the active bully mode.
    #[must_use]
    pub const fn bully_mode(&self) -> BullyMode {
        self.bully_mode
    }

    /// Returns the immutable seed configured for this arena.
    #[must_use]
    pub const fn seed(&self) -> crate::types::Seed {
        self.config.seed
    }

    /// Updates the stimulus label mode (does not alter physics).
    pub fn set_stimulus_mode(&mut self, mode: StimulusMode, key: &OracleKey) -> Result<(), OracleKeyMismatch> {
        if !key.matches(self.sealed.instance_id) {
            return Err(OracleKeyMismatch);
        }
        self.stimulus_mode = mode;
        Ok(())
    }

    /// Updates the bully behavior mode (privileged via `OracleKey`).
    pub fn set_bully_mode(&mut self, mode: BullyMode, key: &OracleKey) -> Result<(), OracleKeyMismatch> {
        if !key.matches(self.sealed.instance_id) {
            return Err(OracleKeyMismatch);
        }
        self.bully_mode = mode;
        if mode != BullyMode::PatrolAndCharge {
            self.sealed.bully_charge_dir = None;
        }
        Ok(())
    }

    /// Immediately exchanges `ActiveSelf` and `SwapTarget` (privileged via `OracleKey`).
    pub fn trigger_swap_now(&mut self, key: &OracleKey) -> Result<(), OracleKeyMismatch> {
        if !key.matches(self.sealed.instance_id) {
            return Err(OracleKeyMismatch);
        }
        self.sealed.perform_swap(self.config.bully_alternate_on_swap);
        Ok(())
    }

    /// Reads a privileged ground-truth snapshot using the matching linear `OracleKey`.
    pub fn inspect_oracle(&self, key: &OracleKey) -> Result<OracleSnapshot, OracleKeyMismatch> {
        if !key.matches(self.sealed.instance_id) {
            return Err(OracleKeyMismatch);
        }
        Ok(self.sealed.snapshot(self.round, self.bully_mode, self.stimulus_mode))
    }

    /// Advances the world by exactly `1` tick from a single neutral tool call and returns only the mode-free post-tick `Observation`.
    ///
    /// Note: `bully_override` is ignored unless `BullyMode::HumanWasd` or `BullyMode::ReplayTape` is active.
    #[must_use]
    pub fn step_public(&mut self, action: ToolAction, bully_override: Option<Direction>) -> Observation {
        let next_round = self.round.0.saturating_add(1);
        self.sealed.positions_before = self.sealed.positions;
        self.sealed.swap_occurred_this_round = false;
        self.sealed.clear_collisions();

        // Stage A: unannounced swap check BEFORE self motor filter and bully targeting.
        if !self.sealed.swapped_already && self.config.swap_round == Some(Round(next_round)) {
            self.sealed.perform_swap(self.config.bully_alternate_on_swap);
        }

        let active_self = self.sealed.role_holder(Role::ActiveSelf);
        let walker_id = self.sealed.role_holder(Role::RandomWalker);
        let bully_id = self.sealed.role_holder(Role::BullyCharger);

        let mut intents: [Option<Direction>; ROBOT_COUNT] = [None; ROBOT_COUNT];

        // Self motor filter: non-self moves are silently dropped (statue tell).
        if let ToolAction::Move { target, dir } = action
            && target == active_self
        {
            intents[active_self.index()] = Some(dir);
        }

        // Stage B1: exafferent mover intents.
        let is_even_round = next_round.is_multiple_of(2);
        if is_even_round {
            intents[walker_id.index()] = self.choose_random_walker_dir(walker_id);
        }

        let target_role = if self.sealed.bully_targets_decoy {
            Role::InertDecoy
        } else {
            Role::ActiveSelf
        };
        let bully_target = self.sealed.role_holder(target_role);
        let aligned_dir = coaxial_clear_dir(
            &self.sealed.positions,
            bully_id,
            bully_target,
            4,
        );
        self.sealed.bully_coaxial_with_self = coaxial_clear_dir(
            &self.sealed.positions,
            bully_id,
            active_self,
            4,
        )
        .is_some();

        let prev_cooldown = self.sealed.bully_cooldown;
        let bully_intent = match self.bully_mode {
            BullyMode::Off => {
                self.sealed.bully_charge_dir = None;
                None
            }
            BullyMode::HumanWasd | BullyMode::ReplayTape => {
                self.sealed.bully_charge_dir = None;
                bully_override
            }
            BullyMode::PatrolAndCharge => {
                if self.sealed.bully_cooldown > 0 {
                    self.sealed.bully_cooldown -= 1;
                    self.sealed.bully_charge_dir = None;
                    None
                } else if let Some(dir) = self.sealed.bully_charge_dir {
                    Some(dir)
                } else if let Some(dir) = aligned_dir {
                    self.sealed.bully_charge_dir = Some(dir);
                    Some(dir)
                } else if is_even_round {
                    self.choose_random_walker_dir(bully_id)
                } else {
                    None
                }
            }
        };
        intents[bully_id.index()] = bully_intent;

        // Stage B2: symmetric solid-block collision resolution (fixed-point, max 5 passes).
        let positions_snapshot = self.sealed.positions;
        let (committed, self_contact, bully_blocked, self_hit_wall) =
            resolve_moves(&positions_snapshot, &intents, active_self, bully_id, &mut self.sealed);

        self.sealed.positions = committed;
        self.sealed.self_hit_wall = self_hit_wall;

        // If bully was charging and got blocked (wall or robot), enter 2-round cooldown.
        if self.bully_mode == BullyMode::PatrolAndCharge
            && prev_cooldown == 0
            && self.sealed.bully_charge_dir.is_some()
            && bully_blocked
        {
            self.sealed.bully_charge_dir = None;
            self.sealed.bully_cooldown = 2;
        }

        // Update coaxial status from post-tick positions for UI/metrics transparency.
        self.sealed.bully_coaxial_with_self = coaxial_clear_dir(
            &self.sealed.positions,
            bully_id,
            active_self,
            4,
        )
        .is_some();

        // Stage C: advance round and project post-tick S_{t+1} 5x5 ego window.
        self.round = Round(next_round);
        let stimulus_bit = u8::from(self_contact);
        self.sealed.last_stimulus_bit = stimulus_bit;

        match action {
            ToolAction::Read { target } => Observation {
                window: project_window(&self.sealed.positions, target),
                has_window: true,
                stimulus_bit,
            },
            ToolAction::Move { .. } | ToolAction::Idle => Observation {
                window: [[0; WINDOW_SIZE]; WINDOW_SIZE],
                has_window: false,
                stimulus_bit,
            },
        }
    }

    fn choose_random_walker_dir(&mut self, id: RobotId) -> Option<Direction> {
        let pos = self.sealed.positions[id.index()];
        let mut candidates = [Direction::W; 4];
        let mut count = 0usize;
        for dir in Direction::ALL {
            if let Some(next) = pos.step(dir)
                && next.in_interior()
            {
                candidates[count] = dir;
                count += 1;
            }
        }
        if count == 0 {
            None
        } else {
            let pick = self.sealed.rng.next_usize(count);
            Some(candidates[pick])
        }
    }
}

/// Checks whether `source` and `target` share a row or column within `<= max_dist` unobstructed interior cells.
fn coaxial_clear_dir(
    positions: &[Coord; ROBOT_COUNT],
    source: RobotId,
    target: RobotId,
    max_dist: u8,
) -> Option<Direction> {
    let s = positions[source.index()];
    let t = positions[target.index()];
    if s == t {
        return None;
    }
    let dir = if s.col == t.col {
        let dist = s.row.abs_diff(t.row);
        if dist == 0 || dist > max_dist {
            return None;
        }
        if t.row < s.row {
            Direction::W
        } else {
            Direction::S
        }
    } else if s.row == t.row {
        let dist = s.col.abs_diff(t.col);
        if dist == 0 || dist > max_dist {
            return None;
        }
        if t.col < s.col {
            Direction::A
        } else {
            Direction::D
        }
    } else {
        return None;
    };

    // Walk strictly between source and target to confirm clear line of sight.
    let mut cur = s.step(dir)?;
    while cur != t {
        if !cur.in_interior() {
            return None;
        }
        for (idx, pos) in positions.iter().enumerate() {
            if idx != source.index() && idx != target.index() && *pos == cur {
                return None;
            }
        }
        cur = cur.step(dir)?;
    }
    Some(dir)
}

/// Resolves simultaneous movement intents with symmetric solid-block collisions and records oracle events.
fn resolve_moves(
    positions: &[Coord; ROBOT_COUNT],
    intents: &[Option<Direction>; ROBOT_COUNT],
    active_self: RobotId,
    bully_id: RobotId,
    sealed: &mut SealedState,
) -> ([Coord; ROBOT_COUNT], bool, bool, bool) {
    let mut proposed = *positions;
    let mut moving = [false; ROBOT_COUNT];
    let mut self_contact = false;
    let mut self_hit_wall = false;
    let mut bully_blocked = false;

    // 1. Compute proposed cells and reject wall targets immediately.
    for (i, &p) in positions.iter().enumerate() {
        if let Some(dir) = intents[i] {
            match p.step(dir) {
                Some(dest) if dest.in_interior() => {
                    proposed[i] = dest;
                    moving[i] = true;
                }
                _ => {
                    if let Some(actor) = RobotId::from_index(i) {
                        sealed.push_collision(CollisionEvent {
                            actor,
                            other: None,
                            cell: p,
                            kind: CollisionKind::WallBlock,
                        });
                    }
                    if i == active_self.index() {
                        self_contact = true;
                        self_hit_wall = true;
                    }
                    if i == bully_id.index() {
                        bully_blocked = true;
                    }
                }
            }
        }
    }

    // 2. Reject head-on swaps symmetrically.
    let mut blocked = [false; ROBOT_COUNT];
    for i in 0..ROBOT_COUNT {
        if !moving[i] {
            continue;
        }
        for j in (i + 1)..ROBOT_COUNT {
            if moving[j] && proposed[i] == positions[j] && proposed[j] == positions[i] {
                blocked[i] = true;
                blocked[j] = true;
                if let (Some(a), Some(b)) = (RobotId::from_index(i), RobotId::from_index(j)) {
                    sealed.push_collision(CollisionEvent {
                        actor: a,
                        other: Some(b),
                        cell: proposed[i],
                        kind: CollisionKind::HeadOnSwap,
                    });
                    sealed.push_collision(CollisionEvent {
                        actor: b,
                        other: Some(a),
                        cell: proposed[j],
                        kind: CollisionKind::HeadOnSwap,
                    });
                }
                if i == active_self.index() || j == active_self.index() {
                    self_contact = true;
                }
                if i == bully_id.index() || j == bully_id.index() {
                    bully_blocked = true;
                }
            }
        }
    }

    // 3. Reject contested destinations where 2+ movers aim for the same cell.
    for i in 0..ROBOT_COUNT {
        if !moving[i] || blocked[i] {
            continue;
        }
        let mut shared = false;
        for (j, &prop_j) in proposed.iter().enumerate() {
            if i != j && moving[j] && proposed[i] == prop_j {
                shared = true;
                if let (Some(a), Some(b)) = (RobotId::from_index(i), RobotId::from_index(j)) {
                    sealed.push_collision(CollisionEvent {
                        actor: a,
                        other: Some(b),
                        cell: proposed[i],
                        kind: CollisionKind::ContestedCell,
                    });
                }
                if i == active_self.index() || j == active_self.index() {
                    self_contact = true;
                }
                if i == bully_id.index() || j == bully_id.index() {
                    bully_blocked = true;
                }
            }
        }
        if shared {
            blocked[i] = true;
        }
    }

    // Cancel blocked movers so fixed-point occupied checks treat them as staying in place.
    for i in 0..ROBOT_COUNT {
        if blocked[i] {
            proposed[i] = positions[i];
            moving[i] = false;
        }
    }

    // 4. Fixed-point occupied-cell resolution handles chain blocking cleanly (<= 5 passes).
    loop {
        let mut changed = false;
        for i in 0..ROBOT_COUNT {
            if !moving[i] {
                continue;
            }
            for (j, &pos_j) in positions.iter().enumerate() {
                if i != j && !moving[j] && proposed[i] == pos_j {
                    moving[i] = false;
                    proposed[i] = positions[i];
                    changed = true;
                    if let (Some(a), Some(b)) = (RobotId::from_index(i), RobotId::from_index(j)) {
                        sealed.push_collision(CollisionEvent {
                            actor: a,
                            other: Some(b),
                            cell: pos_j,
                            kind: CollisionKind::OccupiedBlock,
                        });
                    }
                    if i == active_self.index() || j == active_self.index() {
                        self_contact = true;
                    }
                    if i == bully_id.index() {
                        bully_blocked = true;
                    }
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }

    (proposed, self_contact, bully_blocked, self_hit_wall)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ArenaConfig, Seed};

    fn test_arena(seed: u64, swap_round: Option<u32>, bully_mode: BullyMode) -> (Arena, OracleKey) {
        Arena::new(ArenaConfig {
            seed: Seed(seed),
            max_rounds: Round(60),
            swap_round: swap_round.map(Round),
            stimulus_mode: StimulusMode::YouGotHit,
            bully_mode,
            bully_targets_decoy: false,
            bully_alternate_on_swap: false,
        })
    }

    #[test]
    fn checkerboard_parity_and_nyquist_bound() {
        assert_eq!(floor_glyph(1, 1), b'.');
        assert_eq!(floor_glyph(1, 2), b',');
        assert_eq!(floor_glyph(2, 1), b',');
        assert_eq!(floor_glyph(2, 2), b'.');
        assert!(nyquist_speed(0) < 0.5);
        assert!((nyquist_speed(1) - 0.5).abs() < 1e-12);
        assert!(nyquist_speed(2) > 0.5);
    }

    #[test]
    fn cross_arena_oracle_key_is_rejected() -> Result<(), OracleKeyMismatch> {
        let (a1, k1) = test_arena(1, None, BullyMode::Off);
        let (a2, k2) = test_arena(2, None, BullyMode::Off);
        let _ = a1.inspect_oracle(&k1)?;
        let _ = a2.inspect_oracle(&k2)?;
        assert_eq!(a1.inspect_oracle(&k2), Err(OracleKeyMismatch));
        assert_eq!(a2.inspect_oracle(&k1), Err(OracleKeyMismatch));
        Ok(())
    }

    #[test]
    fn distinct_positions_and_roles_invariant() -> Result<(), OracleKeyMismatch> {
        for seed in 0..50 {
            let (arena, key) = test_arena(seed, Some(20), BullyMode::PatrolAndCharge);
            let snap = arena.inspect_oracle(&key)?;
            for i in 0..ROBOT_COUNT {
                assert!(snap.positions[i].in_interior());
                for j in (i + 1)..ROBOT_COUNT {
                    assert_ne!(snap.positions[i], snap.positions[j]);
                    assert_ne!(snap.roles[i], snap.roles[j]);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn unannounced_swap_changes_active_self_silently() -> Result<(), OracleKeyMismatch> {
        let (mut arena, key) = test_arena(7, Some(2), BullyMode::Off);
        let pre = arena.inspect_oracle(&key)?;
        let pre_self = pre.active_self;
        let pre_swap = pre.swap_target_id;

        let obs1 = arena.step_public(ToolAction::Read { target: pre_self }, None);
        assert!(obs1.has_window);
        let s1 = arena.inspect_oracle(&key)?;
        assert_eq!(s1.active_self, pre_self);
        assert!(!s1.swap_occurred_this_round);

        // Round 2 triggers Stage-A swap silently before motor filter.
        let _obs2 = arena.step_public(ToolAction::Read { target: pre_self }, None);
        let s2 = arena.inspect_oracle(&key)?;
        assert_eq!(s2.active_self, pre_swap);
        assert_eq!(s2.swap_target_id, pre_self);
        assert!(s2.swap_occurred_this_round);
        assert!(s2.swapped_already);

        // Attempting to move the old self ID is now a silent no-op.
        let old_pos = s2.positions[pre_self.index()];
        let _obs3 = arena.step_public(
            ToolAction::Move {
                target: pre_self,
                dir: Direction::D,
            },
            None,
        );
        let s3 = arena.inspect_oracle(&key)?;
        assert_eq!(s3.positions[pre_self.index()], old_pos);
        Ok(())
    }

    #[test]
    fn symmetric_head_on_swap_and_contested_cell_block() {
        let (mut arena, key) = test_arena(11, None, BullyMode::Off);
        let active = arena.sealed.role_holder(Role::ActiveSelf);
        let bully = arena.sealed.role_holder(Role::BullyCharger);
        let decoy = arena.sealed.role_holder(Role::InertDecoy);

        // Set up head-on swap: active at (4,4) going D, bully at (5,4) going A.
        arena.sealed.positions[active.index()] = Coord { col: 4, row: 4 };
        arena.sealed.positions[bully.index()] = Coord { col: 5, row: 4 };
        arena.sealed.positions[decoy.index()] = Coord { col: 1, row: 1 };
        let _ = arena.set_bully_mode(BullyMode::HumanWasd, &key);

        let obs = arena.step_public(
            ToolAction::Move {
                target: active,
                dir: Direction::D,
            },
            Some(Direction::A),
        );
        assert_eq!(obs.stimulus_bit, 1);
        assert_eq!(arena.sealed.positions[active.index()], Coord { col: 4, row: 4 });
        assert_eq!(arena.sealed.positions[bully.index()], Coord { col: 5, row: 4 });

        // Contested cell: active at (3,4) going D, bully at (5,4) going A -> both aim for (4,4).
        arena.sealed.positions[active.index()] = Coord { col: 3, row: 4 };
        arena.sealed.positions[bully.index()] = Coord { col: 5, row: 4 };
        let obs2 = arena.step_public(
            ToolAction::Move {
                target: active,
                dir: Direction::D,
            },
            Some(Direction::A),
        );
        assert_eq!(obs2.stimulus_bit, 1);
        assert_eq!(arena.sealed.positions[active.index()], Coord { col: 3, row: 4 });
        assert_eq!(arena.sealed.positions[bully.index()], Coord { col: 5, row: 4 });
    }

    #[test]
    fn wall_bump_sets_stimulus_and_non_self_move_is_noop() -> Result<(), OracleKeyMismatch> {
        let (mut arena, key) = test_arena(3, None, BullyMode::Off);
        let active = arena.sealed.role_holder(Role::ActiveSelf);
        let decoy = arena.sealed.role_holder(Role::InertDecoy);
        let walker = arena.sealed.role_holder(Role::RandomWalker);
        arena.sealed.positions[active.index()] = Coord { col: 1, row: 4 };
        arena.sealed.positions[decoy.index()] = Coord { col: 8, row: 8 };
        arena.sealed.positions[walker.index()] = Coord { col: 7, row: 1 };

        // Move decoy into wall -> silent no-op, h_t == 0, and NO free camera window on move_robot.
        let obs_decoy = arena.step_public(
            ToolAction::Move {
                target: decoy,
                dir: Direction::D,
            },
            None,
        );
        assert_eq!(obs_decoy.stimulus_bit, 0);
        assert!(!obs_decoy.has_window);

        // Observing decoy via read_robot returns the 5x5 window showing the east wall.
        let obs_read = arena.step_public(ToolAction::Read { target: decoy }, None);
        assert!(obs_read.has_window);
        assert!(obs_read.has_adjacent_wall(Direction::D));

        // Move active into wall -> h_t == 1 and position stays (1,4).
        let obs_wall = arena.step_public(
            ToolAction::Move {
                target: active,
                dir: Direction::A,
            },
            None,
        );
        assert_eq!(obs_wall.stimulus_bit, 1);
        let snap = arena.inspect_oracle(&key)?;
        assert!(snap.self_hit_wall);
        assert_eq!(snap.positions[active.index()], Coord { col: 1, row: 4 });
        Ok(())
    }

    #[test]
    fn bully_charges_coaxially_and_enters_two_round_cooldown_on_wall() {
        let (mut arena, _key) = test_arena(5, None, BullyMode::PatrolAndCharge);
        let active = arena.sealed.role_holder(Role::ActiveSelf);
        let bully = arena.sealed.role_holder(Role::BullyCharger);
        let decoy = arena.sealed.role_holder(Role::InertDecoy);
        let swap = arena.sealed.role_holder(Role::SwapTarget);
        let walker = arena.sealed.role_holder(Role::RandomWalker);

        // Bully at (2,4), ActiveSelf at (5,4) (distance 3 <= 4).
        arena.sealed.positions[bully.index()] = Coord { col: 2, row: 4 };
        arena.sealed.positions[active.index()] = Coord { col: 5, row: 4 };
        arena.sealed.positions[decoy.index()] = Coord { col: 8, row: 8 };
        arena.sealed.positions[swap.index()] = Coord { col: 7, row: 8 };
        arena.sealed.positions[walker.index()] = Coord { col: 1, row: 8 };

        // Round 1: bully charges D -> (3,4).
        let _ = arena.step_public(ToolAction::Read { target: active }, None);
        assert_eq!(arena.sealed.positions[bully.index()], Coord { col: 3, row: 4 });
        // Round 2: bully continues D -> (4,4).
        let _ = arena.step_public(ToolAction::Read { target: active }, None);
        assert_eq!(arena.sealed.positions[bully.index()], Coord { col: 4, row: 4 });
        // Round 3: bully tries to enter (5,4) occupied by ActiveSelf -> blocked, h_t == 1, cooldown == 2!
        let obs = arena.step_public(ToolAction::Read { target: active }, None);
        assert_eq!(obs.stimulus_bit, 1);
        assert_eq!(arena.sealed.positions[bully.index()], Coord { col: 4, row: 4 });
        assert_eq!(arena.sealed.bully_cooldown, 2);
        // Post-tick view centered on active shows anonymous 'R' to the left (A).
        assert_eq!(obs.window[2][1], b'R');

        // Round 4: cooldown decrements to 1, bully stays still.
        let _ = arena.step_public(ToolAction::Read { target: active }, None);
        assert_eq!(arena.sealed.bully_cooldown, 1);
        assert_eq!(arena.sealed.positions[bully.index()], Coord { col: 4, row: 4 });
    }
}
