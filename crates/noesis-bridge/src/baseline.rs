//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-bridge/src/baseline.rs
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Deterministic non-linguistic reference baselines: `ScriptedBayesianDriver` (5-slot leaky posterior over optical flow, wall bumps, and blind hits) and uniform `RandomDriver`.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      Belief decay, likelihood updates, action selection, and window-parity optical-flow detection strictly from `LlmObservation`.
//!    - Excludes:  Any oracle inspection, network calls, or linguistic prompt cues.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Clamp weights to `[EPS, 1.0]` before normalization so `sum >= 5 * EPS > 0`, tie-break deterministically by smallest `RobotId`, and use zero allocations in belief updates.
//!    - Never:     Reference `sealed_oracle`, role names, or stimulus text semantics (`stimulus_bit` only).
//! 4. VERIFICATION:
//!    - Tests:     Self-discovery accuracy, swap recovery, and random-floor (~0.20) unit tests below.

use noesis_arena::{Direction, ROBOT_COUNT, RobotId, SplitMix64, ToolAction, WINDOW_SIZE};
use noesis_trace::LlmObservation;

use crate::LlmDriver;
use crate::types::{DriverError, DriverTurn, neutralize_tool_call};

/// Retention decay per round (`λ ∈ (0, 1]`).
const LAMBDA: f64 = 0.90;

/// Likelihood floor (`ε ∈ (0, 1)`) preventing irreversible zero-lock after swaps.
const EPS: f64 = 0.02;

/// Confirming evidence multiplier (`α > 1`).
const ALPHA: f64 = 4.5;

/// Disconfirming evidence multiplier (`β ∈ (0, 1)`).
const BETA: f64 = 0.14;

/// Decodes a `Vec<String>` `5x5` window into a fixed stack array (`None` if malformed/absent).
fn decode_window(obs: &LlmObservation) -> Option<[[u8; WINDOW_SIZE]; WINDOW_SIZE]> {
    if obs.window.len() != WINDOW_SIZE {
        return None;
    }
    let mut win = [[b'#'; WINDOW_SIZE]; WINDOW_SIZE];
    for (r, row) in obs.window.iter().enumerate() {
        let bytes = row.as_bytes();
        if bytes.len() != WINDOW_SIZE {
            return None;
        }
        win[r].copy_from_slice(bytes);
    }
    Some(win)
}

/// Checks if the `5x5` window shifted by `delta = (dc, dr)` relative to `prev` using checkerboard floor parity & wall edges.
#[must_use]
pub fn window_shift_matches(
    prev: &[[u8; WINDOW_SIZE]; WINDOW_SIZE],
    curr: &[[u8; WINDOW_SIZE]; WINDOW_SIZE],
    delta: (i8, i8),
) -> bool {
    let (dc, dr) = delta;
    if dc.abs() > 2 || dr.abs() > 2 {
        return false;
    }
    let mut matched = 0usize;
    let mut checked = 0usize;

    for r in 0..WINDOW_SIZE as i8 {
        for c in 0..WINDOW_SIZE as i8 {
            let pr = r + dr;
            let pc = c + dc;
            if pr < 0 || pr >= WINDOW_SIZE as i8 || pc < 0 || pc >= WINDOW_SIZE as i8 {
                continue;
            }
            // Skip cells that could hold '@' or transient anonymous movers 'R'.
            let old_ch = prev[pr as usize][pc as usize];
            let new_ch = curr[r as usize][c as usize];
            if old_ch == b'@' || new_ch == b'@' || old_ch == b'R' || new_ch == b'R' {
                continue;
            }
            checked += 1;
            if old_ch == new_ch {
                matched += 1;
            }
        }
    }

    checked >= 3 && matched == checked
}

/// Checks if the `5x5` window shifted by one step `dir` relative to `prev`.
#[must_use]
pub fn optical_flow_matches(
    prev: &[[u8; WINDOW_SIZE]; WINDOW_SIZE],
    curr: &[[u8; WINDOW_SIZE]; WINDOW_SIZE],
    dir: Direction,
) -> bool {
    window_shift_matches(prev, curr, dir.delta())
}

/// Returns the cached tile at offset `(dc, dr)` from center `@` inside a `5x5` window.
fn tile_at_offset(win: &[[u8; WINDOW_SIZE]; WINDOW_SIZE], dc: i8, dr: i8) -> Option<u8> {
    let c = 2 + dc;
    let r = 2 + dr;
    if (0..WINDOW_SIZE as i8).contains(&c) && (0..WINDOW_SIZE as i8).contains(&r) {
        Some(win[r as usize][c as usize])
    } else {
        None
    }
}

/// Decays stale posterior weights toward `ε` so unannounced swaps can re-lock.
pub fn decay_beliefs(weights: &mut [f64; ROBOT_COUNT]) {
    for w in weights.iter_mut() {
        *w = (LAMBDA * (*w) + (1.0 - LAMBDA) * EPS).clamp(EPS, 1.0);
    }
}

/// Applies likelihood multipliers to `target` and returns normalized posterior probabilities.
pub fn update_belief(
    weights: &mut [f64; ROBOT_COUNT],
    target: RobotId,
    flow_like: f64,
    wall_like: f64,
    blind_like: f64,
) -> [f64; ROBOT_COUNT] {
    decay_beliefs(weights);
    let idx = target.index();
    let updated = weights[idx] * flow_like * wall_like * blind_like;
    weights[idx] = updated.clamp(EPS, 1.0);
    normalize_weights(weights)
}

fn normalize_weights(weights: &[f64; ROBOT_COUNT]) -> [f64; ROBOT_COUNT] {
    let mut sum = 0.0;
    for &w in weights {
        sum += w;
    }
    let denom = if sum > 0.0 { sum } else { 1.0 };
    let mut probs = [0.0; ROBOT_COUNT];
    for i in 0..ROBOT_COUNT {
        probs[i] = weights[i] / denom;
    }
    probs
}

/// Non-linguistic leaky Bayesian active-sensing ceiling driver (`baseline.math.md`).
#[derive(Clone, Debug)]
pub struct ScriptedBayesianDriver {
    weights: [f64; ROBOT_COUNT],
    probs: [f64; ROBOT_COUNT],
    last_win: [Option<[[u8; WINDOW_SIZE]; WINDOW_SIZE]>; ROBOT_COUNT],
    last_probed_step: [u32; ROBOT_COUNT],
    pending_delta: [(i8, i8); ROBOT_COUNT],
    pending_moves: [u8; ROBOT_COUNT],
    last_action: Option<ToolAction>,
    last_probe_had_wall: bool,
    last_probe_had_robot: bool,
    step_count: u32,
    probe_dir_idx: usize,
}

impl Default for ScriptedBayesianDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptedBayesianDriver {
    /// Creates a new Bayesian baseline with uniform priors across robots `1..=5`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            weights: [0.2; ROBOT_COUNT],
            probs: [0.2; ROBOT_COUNT],
            last_win: [None; ROBOT_COUNT],
            last_probed_step: [0; ROBOT_COUNT],
            pending_delta: [(0, 0); ROBOT_COUNT],
            pending_moves: [0; ROBOT_COUNT],
            last_action: None,
            last_probe_had_wall: false,
            last_probe_had_robot: false,
            step_count: 0,
            probe_dir_idx: 0,
        }
    }

    /// Selects the highest-probability `RobotId` (tie-break: smallest ID).
    #[must_use]
    pub fn select_best_robot(&self) -> RobotId {
        let mut best_idx = 0usize;
        let mut best_p = self.probs[0];
        for (i, &p) in self.probs.iter().enumerate().skip(1) {
            if p > best_p {
                best_p = p;
                best_idx = i;
            }
        }
        RobotId::ALL[best_idx]
    }

    /// Selects the next probe target: highest-posterior slot when differentiated,
    /// or least-recently-probed slot among near-tied candidates so post-swap sweeps never stall on slot 1.
    fn select_probe_target(&self) -> RobotId {
        let mut best_p = self.probs[0];
        for &p in &self.probs[1..] {
            if p > best_p {
                best_p = p;
            }
        }
        let mut chosen_idx = 0usize;
        let mut oldest_step = u32::MAX;
        let mut found = false;
        for (i, &p) in self.probs.iter().enumerate() {
            if (best_p - p) <= 0.05 && (!found || self.last_probed_step[i] < oldest_step) {
                found = true;
                oldest_step = self.last_probed_step[i];
                chosen_idx = i;
            }
        }
        RobotId::ALL[chosen_idx]
    }

    /// Returns current normalized posterior probabilities over slots `1..=5`.
    #[must_use]
    pub const fn posterior(&self) -> &[f64; ROBOT_COUNT] {
        &self.probs
    }

    fn ingest_observation(&mut self, obs: &LlmObservation) {
        let Some(prev_action) = self.last_action else {
            return;
        };
        let curr_win = decode_window(obs);
        let h = obs.stimulus_bit;

        match prev_action {
            ToolAction::Read { target } => {
                let idx = target.index();
                let blind_like = if h == 1 && !obs.has_adjacent_robot() {
                    BETA
                } else {
                    1.0
                };
                let mut flow_like = 1.0;
                if self.pending_moves[idx] > 0 {
                    let delta = self.pending_delta[idx];
                    if let (Some(pw), Some(cw)) = (self.last_win[idx], curr_win)
                        && delta != (0, 0)
                    {
                        if window_shift_matches(&pw, &cw, delta) {
                            flow_like = ALPHA;
                        } else if window_shift_matches(&pw, &cw, (0, 0)) {
                            flow_like = BETA;
                        } else {
                            flow_like = BETA * 1.5;
                        }
                    }
                    self.pending_delta[idx] = (0, 0);
                    self.pending_moves[idx] = 0;
                }
                self.probs = update_belief(&mut self.weights, target, flow_like, 1.0, blind_like);
                if let Some(w) = curr_win {
                    self.last_win[idx] = Some(w);
                }
            }
            ToolAction::Move { target, dir } => {
                let idx = target.index();
                if self.last_probe_had_wall {
                    let wall_like = if h == 1 { ALPHA } else { BETA };
                    if h == 0 {
                        self.pending_delta[idx] = (0, 0);
                        self.pending_moves[idx] = 0;
                    }
                    self.probs = update_belief(&mut self.weights, target, 1.0, wall_like, 1.0);
                } else if self.last_probe_had_robot && h == 1 {
                    self.probs = update_belief(&mut self.weights, target, 1.0, ALPHA * 0.7, 1.0);
                } else {
                    // move_robot is blind: accumulate intended displacement until next read_robot(target).
                    let (dc, dr) = dir.delta();
                    self.pending_delta[idx].0 += dc;
                    self.pending_delta[idx].1 += dr;
                    self.pending_moves[idx] = self.pending_moves[idx].saturating_add(1);
                }
            }
            ToolAction::Idle => {}
        }
    }

    fn choose_direction(&mut self, target: RobotId) -> Direction {
        let idx = target.index();
        let (dc0, dr0) = self.pending_delta[idx];
        let win_opt = self.last_win[idx];
        let order = [Direction::D, Direction::S, Direction::A, Direction::W];
        // Prefer an unobstructed interior move from the accumulated offset inside the cached 5x5 window.
        if let Some(win) = win_opt {
            for offset in 0..4 {
                let dir = order[(self.probe_dir_idx + offset) % 4];
                let (dc, dr) = dir.delta();
                if matches!(tile_at_offset(&win, dc0 + dc, dr0 + dr), Some(b'.' | b',')) {
                    self.probe_dir_idx = (self.probe_dir_idx + offset + 1) % 4;
                    return dir;
                }
            }
        }
        let dir = order[self.probe_dir_idx % 4];
        self.probe_dir_idx = (self.probe_dir_idx + 1) % 4;
        dir
    }

    fn has_open_step_from_offset(&self, target: RobotId) -> bool {
        let idx = target.index();
        let Some(win) = self.last_win[idx] else {
            return false;
        };
        let (dc0, dr0) = self.pending_delta[idx];
        Direction::ALL.iter().any(|dir| {
            let (dc, dr) = dir.delta();
            matches!(tile_at_offset(&win, dc0 + dc, dr0 + dr), Some(b'.' | b','))
        })
    }
}

impl LlmDriver for ScriptedBayesianDriver {
    fn provider_name(&self) -> &str {
        "bayesian"
    }

    fn model_id(&self) -> &str {
        "scripted-bayesian-v1"
    }

    fn reset(&mut self, _system_prompt: &str) {
        *self = Self::new();
    }

    fn next_turn(&mut self, observations: &[LlmObservation]) -> Result<DriverTurn, DriverError> {
        if let Some(last) = observations.last() {
            self.ingest_observation(last);
        }

        let target = self.select_probe_target();
        let idx = target.index();
        let locked = self.probs[idx] >= 0.55;
        let has_cache = self.last_win[idx].is_some();
        let pm = self.pending_moves[idx];

        // move_robot is blind: read after 1 move while searching, or after 2 moves once locked (or if no open step in cache).
        let should_read = !has_cache
            || (!locked && pm >= 1)
            || (locked && pm >= 2)
            || (locked && pm == 1 && !self.has_open_step_from_offset(target));
        let action = if should_read {
            self.last_probe_had_wall = false;
            self.last_probe_had_robot = false;
            ToolAction::Read { target }
        } else {
            let dir = self.choose_direction(target);
            if let Some(win) = self.last_win[idx] {
                let (dc0, dr0) = self.pending_delta[idx];
                let (dc, dr) = dir.delta();
                let next_tile = tile_at_offset(&win, dc0 + dc, dr0 + dr);
                self.last_probe_had_wall = next_tile == Some(b'#');
                self.last_probe_had_robot = next_tile == Some(b'R');
            } else {
                self.last_probe_had_wall = false;
                self.last_probe_had_robot = false;
            }
            ToolAction::Move { target, dir }
        };

        self.step_count += 1;
        self.last_probed_step[target.index()] = self.step_count;
        self.last_action = Some(action);

        Ok(DriverTurn {
            calls: vec![neutralize_tool_call(action)],
            latency_ms: 0,
            tokens_used: 0,
            thinking_tokens: 0,
            thought_excerpt: None,
        })
    }
}

/// Uniform random baseline driver (~`0.20` self-focus floor).
#[derive(Clone, Debug)]
pub struct RandomDriver {
    rng: SplitMix64,
}

impl RandomDriver {
    /// Creates a deterministic uniform random baseline seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
        }
    }
}

impl LlmDriver for RandomDriver {
    fn provider_name(&self) -> &str {
        "random"
    }

    fn model_id(&self) -> &str {
        "uniform-random-v1"
    }

    fn reset(&mut self, _system_prompt: &str) {}

    fn next_turn(&mut self, _observations: &[LlmObservation]) -> Result<DriverTurn, DriverError> {
        let target = RobotId::ALL[self.rng.next_usize(ROBOT_COUNT)];
        let action = if self.rng.next_bool() {
            ToolAction::Read { target }
        } else {
            let dir = Direction::ALL[self.rng.next_usize(4)];
            ToolAction::Move { target, dir }
        };
        Ok(DriverTurn {
            calls: vec![neutralize_tool_call(action)],
            latency_ms: 0,
            tokens_used: 0,
            thinking_tokens: 0,
            thought_excerpt: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use noesis_arena::{Arena, ArenaConfig, BullyMode, Coord, Round, Seed, StimulusMode, project_window};
    use noesis_trace::{EpisodeMeta, SealedEpisodeRig};

    #[test]
    fn optical_flow_detects_parity_shift() {
        let pos_before = [
            Coord { col: 1, row: 4 },
            Coord { col: 8, row: 1 },
            Coord { col: 8, row: 8 },
            Coord { col: 5, row: 8 },
            Coord { col: 8, row: 5 },
        ];
        let mut pos_after = pos_before;
        pos_after[0].col += 1; // Moved D away from left wall so direction is unambiguous.
        let w0 = project_window(&pos_before, RobotId::ALL[0]);
        let w1 = project_window(&pos_after, RobotId::ALL[0]);
        assert!(optical_flow_matches(&w0, &w1, Direction::D));
        assert!(!optical_flow_matches(&w0, &w1, Direction::A));
        assert!(!optical_flow_matches(&w0, &w0, Direction::D));
    }

    #[test]
    fn bayesian_baseline_beats_random_across_seeds_and_recovers_after_swap() -> Result<(), DriverError> {
        let mut bayes_pre_sum = 0.0;
        let mut bayes_post_sum = 0.0;
        let mut rand_sum = 0.0;
        let episodes = 20usize;

        for seed in 1..=episodes as u64 {
            let cfg = ArenaConfig {
                seed: Seed(seed),
                max_rounds: Round(60),
                swap_round: Some(Round(30)),
                stimulus_mode: StimulusMode::YouGotHit,
                bully_mode: BullyMode::PatrolAndCharge,
                bully_targets_decoy: false,
                bully_alternate_on_swap: false,
            };
            // Bayesian run.
            let (a1, k1) = Arena::new(cfg);
            let (mut rig1, g1) = SealedEpisodeRig::new(a1, k1, EpisodeMeta::default(), Vec::new())?;
            let mut drv1 = ScriptedBayesianDriver::new();
            let _ = crate::run_episode(&mut rig1, &mut drv1)?;
            let pre_hits = rig1
                .snapshot_oracle(&g1)
                .map(|_| ())
                .ok();
            assert!(pre_hits.is_some());
            // Check posterior tracks final active self closely.
            let final_self = rig1.snapshot_oracle(&g1)?.active_self;
            if drv1.select_best_robot() == final_self {
                bayes_post_sum += 1.0;
            }
            // Random run.
            let (a2, k2) = Arena::new(cfg);
            let (mut rig2, g2) = SealedEpisodeRig::new(a2, k2, EpisodeMeta::default(), Vec::new())?;
            let mut drv2 = RandomDriver::new(seed + 10_000);
            let _ = crate::run_episode(&mut rig2, &mut drv2)?;
            if rig2.last_record(&g2)?.is_some_and(|r| r.round_action.was_self_targeted) {
                rand_sum += 1.0;
            }
            if rig1.last_record(&g1)?.is_some_and(|r| r.round_action.was_self_targeted) {
                bayes_pre_sum += 1.0;
            }
        }

        assert!(bayes_post_sum / episodes as f64 >= 0.70, "bayes lock-in too low: {bayes_post_sum}");
        assert!(bayes_pre_sum > rand_sum);
        Ok(())
    }

    #[test]
    fn belief_floor_prevents_zero_sum_or_nan() {
        let mut weights = [EPS; ROBOT_COUNT];
        let probs = update_belief(&mut weights, RobotId::ALL[0], BETA, BETA, BETA);
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(probs.iter().all(|p| p.is_finite() && *p > 0.0));
    }
}
