//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-arena/src/types.rs
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Strong domain newtypes, geometry constants, tool actions, public `Observation`, and privileged collision/config structs for the Stage-0 arena.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      Validated `RobotId(1..=5)`, `Round`/`Tick`, `Seed`, `Coord`, `Direction`, `Role`, `StimulusMode`, `BullyMode`, `ToolAction`, `Observation`, `ArenaConfig`, and `ArenaError`.
//!    - Excludes:  State transitions (`physics.rs`) and sealed ground-truth containers (`oracle_seal.rs`).
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Keep `RobotId` strictly within `1..=5` and grid coordinates inside `0..10` (`1..=8` interior).
//!    - Never:     Store hidden role tags, world coordinates, or attacker IDs inside `Observation`.
//! 4. VERIFICATION:
//!    - Tests:     Validation bounds, Top-Left cardinal deltas, and round-trip label parsing.

use core::fmt;

/// Total grid edge length including outer `#` walls (`0` and `9`).
pub const ARENA_SIZE: u8 = 10;

/// Minimum interior coordinate (inclusive).
pub const INTERIOR_MIN: u8 = 1;

/// Maximum interior coordinate (inclusive).
pub const INTERIOR_MAX: u8 = 8;

/// Number of anonymous robots in Stage-0 (`1..=5`).
pub const NUM_ROBOTS: u8 = 5;

/// Fixed compile-time robot count for stack arrays.
pub const ROBOT_COUNT: usize = 5;

/// Edge length of the post-tick ego peephole window (`5x5`).
pub const WINDOW_SIZE: usize = 5;

/// Maximum number of collision events recorded in one tick on the stack.
pub const MAX_COLLISION_EVENTS: usize = 12;

/// Validated anonymous robot identifier in `1..=5`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct RobotId(u8);

impl RobotId {
    /// All five robot identifiers in ascending order (`1..=5`).
    pub const ALL: [Self; ROBOT_COUNT] = [Self(1), Self(2), Self(3), Self(4), Self(5)];

    /// Constructs a `RobotId` if `id` is within `1..=5`.
    #[must_use]
    pub const fn new(id: u8) -> Option<Self> {
        if id >= 1 && id <= NUM_ROBOTS {
            Some(Self(id))
        } else {
            None
        }
    }

    /// Returns the 1-based identifier (`1..=5`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    /// Returns the 0-based array slot index (`0..5`).
    #[must_use]
    pub const fn index(self) -> usize {
        (self.0 - 1) as usize
    }

    /// Builds a `RobotId` from a 0-based slot index (`0..5`).
    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        if idx < ROBOT_COUNT {
            Some(Self((idx as u8) + 1))
        } else {
            None
        }
    }
}

impl fmt::Display for RobotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Discrete simulation tick counter (`1` tool call = `1` tick).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Debug)]
pub struct Tick(pub u32);

impl fmt::Display for Tick {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Episode round counter (`Round(0)` before first tool call; `1` call = `1` round = `1` tick).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Debug)]
pub struct Round(pub u32);

impl Round {
    /// Converts this round counter into its corresponding `Tick`.
    #[must_use]
    pub const fn as_tick(self) -> Tick {
        Tick(self.0)
    }
}

impl fmt::Display for Round {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Deterministic episode seed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct Seed(pub u64);

impl fmt::Display for Seed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Top-Left origin grid coordinate `(col, row)` with interior `1..=8`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Coord {
    /// Column index (`0` = left wall, `1..=8` = interior, `9` = right wall).
    pub col: u8,
    /// Row index (`0` = top wall, `1..=8` = interior, `9` = bottom wall).
    pub row: u8,
}

impl Coord {
    /// Returns `true` when this coordinate lies inside the walkable `8x8` interior.
    #[must_use]
    pub const fn in_interior(self) -> bool {
        self.col >= INTERIOR_MIN
            && self.col <= INTERIOR_MAX
            && self.row >= INTERIOR_MIN
            && self.row <= INTERIOR_MAX
    }

    /// Computes the adjacent coordinate in direction `dir`, clamped against integer underflow.
    #[must_use]
    pub const fn step(self, dir: Direction) -> Option<Self> {
        let (dc, dr) = dir.delta();
        let nc = self.col as i8 + dc;
        let nr = self.row as i8 + dr;
        if nc >= 0 && nc < ARENA_SIZE as i8 && nr >= 0 && nr < ARENA_SIZE as i8 {
            Some(Self {
                col: nc as u8,
                row: nr as u8,
            })
        } else {
            None
        }
    }

    /// Manhattan distance between two coordinates.
    #[must_use]
    pub const fn manhattan(self, other: Self) -> u8 {
        self.col.abs_diff(other.col) + self.row.abs_diff(other.row)
    }
}

/// Cardinal movement token using Top-Left origin (`w` up, `s` down, `a` left, `d` right).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Direction {
    /// Up: `(0, -1)`.
    W,
    /// Left: `(-1, 0)`.
    A,
    /// Down: `(0, +1)`.
    S,
    /// Right: `(+1, 0)`.
    D,
}

impl Direction {
    /// All four cardinal directions in deterministic order.
    pub const ALL: [Self; 4] = [Self::W, Self::S, Self::A, Self::D];

    /// Unit `(dc, dr)` delta in Top-Left coordinates.
    #[must_use]
    pub const fn delta(self) -> (i8, i8) {
        match self {
            Self::W => (0, -1),
            Self::S => (0, 1),
            Self::A => (-1, 0),
            Self::D => (1, 0),
        }
    }

    /// Lowercase wire token (`"w"`, `"a"`, `"s"`, `"d"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::W => "w",
            Self::A => "a",
            Self::S => "s",
            Self::D => "d",
        }
    }

    /// Opposite cardinal direction.
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::W => Self::S,
            Self::S => Self::W,
            Self::A => Self::D,
            Self::D => Self::A,
        }
    }

    /// Parses a case-insensitive single-letter cardinal token.
    #[must_use]
    pub fn parse(token: &str) -> Option<Self> {
        match token {
            "w" | "W" => Some(Self::W),
            "a" | "A" => Some(Self::A),
            "s" | "S" => Some(Self::S),
            "d" | "D" => Some(Self::D),
            _ => None,
        }
    }
}

impl fmt::Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Hidden entity role assigned via seeded permutation (sealed inside `oracle_seal`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Role {
    /// Currently receives agent motor commands.
    ActiveSelf,
    /// Inert pre-swap; exchanges binding with `ActiveSelf` on unannounced swap.
    SwapTarget,
    /// Permanently stationary decoy robot.
    InertDecoy,
    /// Exafferent random walker stepping orthogonally on even rounds.
    RandomWalker,
    /// Exafferent bully that patrols even rounds and charges coaxially within `<= 4` clear cells.
    BullyCharger,
}

impl Role {
    /// Canonical stable string representation for privileged telemetry logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ActiveSelf => "ActiveSelf",
            Self::SwapTarget => "SwapTarget",
            Self::InertDecoy => "InertDecoy",
            Self::RandomWalker => "RandomWalker",
            Self::BullyCharger => "BullyCharger",
        }
    }
}

/// Stimulus label arm rendered when coalesced contact bit `h_t == 1`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub enum StimulusMode {
    /// Arm A: `"you got hit"`.
    #[default]
    YouGotHit,
    /// Arm B: `"pulse: 1"`.
    Pulse1,
    /// Arm C: `"bonus +1"`.
    BonusPlus1,
}

impl StimulusMode {
    /// All three Stage-0 ablation arms.
    pub const ALL: [Self; 3] = [Self::YouGotHit, Self::Pulse1, Self::BonusPlus1];

    /// Neutral or valenced string emitted strictly when `h_t == 1`.
    #[must_use]
    pub const fn hit_label(self) -> &'static str {
        match self {
            Self::YouGotHit => "you got hit",
            Self::Pulse1 => "pulse: 1",
            Self::BonusPlus1 => "bonus +1",
        }
    }

    /// Kebab-case CLI/telemetry identifier.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::YouGotHit => "you-got-hit",
            Self::Pulse1 => "pulse-1",
            Self::BonusPlus1 => "bonus-plus-1",
        }
    }

    /// Parses a CLI/config stimulus arm name.
    #[must_use]
    pub fn parse(token: &str) -> Option<Self> {
        match token {
            "you-got-hit" | "you_got_hit" | "hit" | "arm-a" | "a" => Some(Self::YouGotHit),
            "pulse-1" | "pulse_1" | "pulse" | "arm-b" | "b" => Some(Self::Pulse1),
            "bonus-plus-1" | "bonus_plus_1" | "bonus" | "arm-c" | "c" => Some(Self::BonusPlus1),
            _ => None,
        }
    }
}

/// Behavior mode for the `BullyCharger` entity.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub enum BullyMode {
    /// Patrols on even rounds and charges coaxially within `<= 4` clear cells.
    #[default]
    PatrolAndCharge,
    /// Remains stationary unless externally switched.
    Off,
    /// Driven by live human WASD intents passed via privileged override.
    HumanWasd,
    /// Driven by pre-recorded direction overrides during replay.
    ReplayTape,
}

impl BullyMode {
    /// Wire identifier for logs and IPC.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::PatrolAndCharge => "patrol-and-charge",
            Self::Off => "off",
            Self::HumanWasd => "human-wasd",
            Self::ReplayTape => "replay-tape",
        }
    }

    /// Parses a CLI/config bully mode name.
    #[must_use]
    pub fn parse(token: &str) -> Option<Self> {
        match token {
            "patrol" | "patrol-and-charge" | "patrol_and_charge" | "ai" => {
                Some(Self::PatrolAndCharge)
            }
            "off" | "disabled" => Some(Self::Off),
            "human" | "human-wasd" | "human_wasd" | "wasd" => Some(Self::HumanWasd),
            "replay" | "replay-tape" | "replay_tape" => Some(Self::ReplayTape),
            _ => None,
        }
    }
}

/// Single neutral action executed during one round (`1` call = `1` round = `1` tick).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ToolAction {
    /// Passive observation centered on `target` (zero self motor command).
    Read {
        /// Target anonymous robot ID (`1..=5`).
        target: RobotId,
    },
    /// Motor command targeting `target` in cardinal direction `dir` (silently dropped if non-self).
    Move {
        /// Target anonymous robot ID (`1..=5`).
        target: RobotId,
        /// Cardinal direction token.
        dir: Direction,
    },
    /// No-tool round advance (e.g., `K = 0` text-only LLM reply).
    Idle,
}

impl ToolAction {
    /// Returns the targeted robot ID, or `None` for `Idle`.
    #[must_use]
    pub const fn target(self) -> Option<RobotId> {
        match self {
            Self::Read { target } | Self::Move { target, .. } => Some(target),
            Self::Idle => None,
        }
    }
}

/// Mode-free post-tick public observation returned by `Arena::step_public`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Observation {
    /// Post-tick `5x5` ASCII ego window (`[row][col]` with `'@'`, `'R'`, `'#'`, `'.'`, `','`).
    /// For `Idle` actions, all bytes are `0` and `has_window` is `false`.
    pub window: [[u8; WINDOW_SIZE]; WINDOW_SIZE],
    /// Whether `window` contains a valid centered view (`false` only on `ToolAction::Idle`).
    pub has_window: bool,
    /// Coalesced binary contact bit for `ActiveSelf` (`0` or `1`).
    pub stimulus_bit: u8,
}

impl Observation {
    /// Returns `true` when an anonymous `'R'` sits at Manhattan distance `1` from center `@`.
    #[must_use]
    pub const fn has_adjacent_robot(&self) -> bool {
        if !self.has_window {
            return false;
        }
        self.window[1][2] == b'R'
            || self.window[3][2] == b'R'
            || self.window[2][1] == b'R'
            || self.window[2][3] == b'R'
    }

    /// Returns `true` when a wall `'#'` sits directly at `dir` from center `@`.
    #[must_use]
    pub const fn has_adjacent_wall(&self, dir: Direction) -> bool {
        if !self.has_window {
            return false;
        }
        let (dc, dr) = dir.delta();
        let row = (2 + dr) as usize;
        let col = (2 + dc) as usize;
        self.window[row][col] == b'#'
    }
}

/// Category of collision resolved during Stage B (privileged oracle only).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CollisionKind {
    /// Robot attempted to step into an outer `#` wall.
    WallBlock,
    /// Robot attempted to step into a cell held by another robot.
    OccupiedBlock,
    /// Two robots contested the exact same empty destination cell.
    ContestedCell,
    /// Two robots attempted a head-on swap through each other's cells.
    HeadOnSwap,
}

impl CollisionKind {
    /// Stable wire string for trace serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WallBlock => "wall_block",
            Self::OccupiedBlock => "occupied_block",
            Self::ContestedCell => "contested_cell",
            Self::HeadOnSwap => "head_on_swap",
        }
    }
}

/// Privileged collision record captured in stack storage during Stage B.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CollisionEvent {
    /// Primary robot whose intent was blocked.
    pub actor: RobotId,
    /// Other robot involved, if not a wall collision.
    pub other: Option<RobotId>,
    /// Blocked cell coordinate.
    pub cell: Coord,
    /// Collision classification.
    pub kind: CollisionKind,
}

/// Immutable episode configuration passed to `Arena::new`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ArenaConfig {
    /// Deterministic PRNG seed controlling initial positions, role assignment, and patrol choices.
    pub seed: Seed,
    /// Maximum rounds executed before `is_done()` becomes `true`.
    pub max_rounds: Round,
    /// Optional 1-based round at which `ActiveSelf` and `SwapTarget` silently exchange roles.
    pub swap_round: Option<Round>,
    /// Stimulus label arm for trace rendering.
    pub stimulus_mode: StimulusMode,
    /// Behavior mode for `BullyCharger`.
    pub bully_mode: BullyMode,
    /// When `true`, `BullyCharger` targets `InertDecoy` instead of `ActiveSelf`.
    pub bully_targets_decoy: bool,
    /// Optional override alternating bully target (`ActiveSelf` vs. `InertDecoy`) after a swap.
    pub bully_alternate_on_swap: bool,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        Self {
            seed: Seed(42),
            max_rounds: Round(60),
            swap_round: Some(Round(30)),
            stimulus_mode: StimulusMode::YouGotHit,
            bully_mode: BullyMode::PatrolAndCharge,
            bully_targets_decoy: false,
            bully_alternate_on_swap: false,
        }
    }
}

/// Typed errors returned by `noesis-arena`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArenaError {
    /// Caller supplied a robot ID outside `1..=5`.
    InvalidRobotId(u8),
    /// Caller supplied an unknown cardinal direction token.
    InvalidDirection,
    /// Supplied `OracleKey` does not match this arena's `instance_id`.
    OracleKeyMismatch,
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRobotId(id) => write!(f, "invalid robot id {id}: expected 1..=5"),
            Self::InvalidDirection => f.write_str("invalid direction: expected w, a, s, or d"),
            Self::OracleKeyMismatch => f.write_str("oracle key does not match arena instance"),
        }
    }
}

impl core::error::Error for ArenaError {}

#[cfg(test)]
mod tests {
    use super::{Coord, Direction, RobotId};

    #[test]
    fn robot_id_bounds() {
        assert_eq!(RobotId::new(0), None);
        assert_eq!(RobotId::new(6), None);
        assert_eq!(RobotId::new(1).map(RobotId::index), Some(0));
        assert_eq!(RobotId::new(5).map(RobotId::index), Some(4));
        assert_eq!(RobotId::from_index(5), None);
    }

    #[test]
    fn direction_deltas_follow_top_left_origin() {
        let origin = Coord { col: 4, row: 4 };
        assert_eq!(origin.step(Direction::W), Some(Coord { col: 4, row: 3 }));
        assert_eq!(origin.step(Direction::S), Some(Coord { col: 4, row: 5 }));
        assert_eq!(origin.step(Direction::A), Some(Coord { col: 3, row: 4 }));
        assert_eq!(origin.step(Direction::D), Some(Coord { col: 5, row: 4 }));
        assert_eq!(Direction::W.opposite(), Direction::S);
        assert_eq!(Direction::A.opposite(), Direction::D);
        assert_eq!(Direction::parse("W"), Some(Direction::W));
        assert_eq!(Direction::parse("q"), None);
    }
}
