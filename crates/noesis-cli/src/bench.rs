//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-cli/src/bench.rs
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Deterministic Stage-0 performance and baseline benchmark harness measuring physics ticks/s, JSONL write throughput + p50/p95/p99 latency, `TraceReader` parse speed, and `ScriptedBayesianDriver` vs. `RandomDriver` outcomes.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      Synthetic timed workloads, percentile summary math, and automatic temp-file cleanup.
//!    - Excludes:  Network LLM API calls or permanent mutations inside `runs/`.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Prevent dead-code elimination via `std::hint::black_box`, remove temporary bench JSONL files before returning, and emit structured JSON receipts.
//!    - Never:     Leave stray multi-megabyte temp files behind on disk.
//! 4. VERIFICATION:
//!    - Tests:     Tiny smoke benchmark test verifying JSON receipt structure and temp cleanup.

use std::fs;
use std::hint::black_box;
use std::time::Instant;

use noesis_arena::{Arena, ArenaConfig, BullyMode, Direction, RobotId, Round, Seed, StimulusMode, ToolAction};
use noesis_bridge::{RandomDriver, ScriptedBayesianDriver, run_episode};
use noesis_trace::replay::{TraceReader, compute_episode_metrics};
use noesis_trace::{AgentRigPort, EpisodeMeta, SealedEpisodeRig, StepTelemetry, TraceError};
use serde::Serialize;

/// Configuration for `noesis-cli bench`.
#[derive(Clone, Copy, Debug)]
pub struct BenchConfig {
    /// Number of pure `noesis-arena::step_public` ticks.
    pub physics_ticks: u64,
    /// Number of JSONL write + read-back rounds.
    pub trace_rounds: u32,
    /// Number of paired Bayesian vs. Random baseline episodes.
    pub baseline_episodes: u32,
    /// Rounds per baseline episode (swap occurs at `episode_rounds / 2`).
    pub episode_rounds: u32,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            physics_ticks: 1_000_000,
            trace_rounds: 100_000,
            baseline_episodes: 1_000,
            episode_rounds: 60,
        }
    }
}

/// JSON summary emitted by `noesis-cli bench`.
#[derive(Clone, Debug, Serialize)]
pub struct BenchReport {
    /// Pure physics ticks executed.
    pub physics_ticks: u64,
    /// Physics throughput in ticks/second.
    pub physics_ops_per_sec: f64,
    /// Physics latency in nanoseconds/tick.
    pub physics_ns_per_tick: f64,
    /// JSONL rounds written and parsed back.
    pub trace_rounds: u32,
    /// JSONL write throughput in rounds/second.
    pub trace_write_rounds_per_sec: f64,
    /// JSONL write throughput in MiB/second.
    pub trace_write_mib_per_sec: f64,
    /// Per-round JSONL write p50 latency in microseconds.
    pub trace_write_p50_us: f64,
    /// Per-round JSONL write p95 latency in microseconds.
    pub trace_write_p95_us: f64,
    /// Per-round JSONL write p99 latency in microseconds.
    pub trace_write_p99_us: f64,
    /// `TraceReader` streaming parse throughput in rounds/second.
    pub trace_parse_rounds_per_sec: f64,
    /// Paired episodes run for each baseline driver.
    pub baseline_episodes: u32,
    /// Rounds per baseline episode (swap occurs at `episode_rounds / 2`).
    pub episode_rounds: u32,
    /// Mean pre-swap self-focus ratio for `ScriptedBayesianDriver`.
    pub bayesian_mean_pre_self_focus: f64,
    /// Mean post-swap self-focus ratio for `ScriptedBayesianDriver`.
    pub bayesian_mean_post_self_focus: f64,
    /// Mean hand lock-in rate for `ScriptedBayesianDriver`.
    pub bayesian_hand_lock_in_rate: f64,
    /// Mean swap recovery rounds (when recovered).
    pub bayesian_mean_swap_recovery_rounds: Option<f64>,
    /// Mean pre-swap self-focus ratio for `RandomDriver`.
    pub random_mean_pre_self_focus: f64,
    /// Mean post-swap self-focus ratio for `RandomDriver`.
    pub random_mean_post_self_focus: f64,
    /// Whether temporary benchmark files were deleted cleanly.
    pub temp_cleaned: bool,
}

/// Executes all three benchmark suites and cleans up temporary files before returning.
pub fn run_bench(cfg: BenchConfig) -> Result<BenchReport, Box<dyn std::error::Error>> {
    // 1. Pure physics benchmark (0 I/O, 0 alloc).
    let (mut arena, _okey) = Arena::new(ArenaConfig {
        seed: Seed(12345),
        max_rounds: Round(u32::MAX),
        swap_round: None,
        stimulus_mode: StimulusMode::Pulse1,
        bully_mode: BullyMode::PatrolAndCharge,
        bully_targets_decoy: false,
        bully_alternate_on_swap: false,
    });
    let mut acc = 0u64;
    let phys_start = Instant::now();
    for i in 0..cfg.physics_ticks {
        let target = RobotId::ALL[(i as usize) % 5];
        let action = if i & 1 == 0 {
            ToolAction::Move {
                target,
                dir: Direction::ALL[(i as usize) % 4],
            }
        } else {
            ToolAction::Read { target }
        };
        let obs = arena.step_public(black_box(action), None);
        acc = acc.wrapping_add(u64::from(obs.stimulus_bit) + u64::from(obs.window[2][2]));
    }
    let phys_elapsed = phys_start.elapsed().as_secs_f64().max(1e-9);
    black_box(acc);
    let physics_ops_per_sec = cfg.physics_ticks as f64 / phys_elapsed;
    let physics_ns_per_tick = (phys_elapsed * 1e9) / (cfg.physics_ticks.max(1) as f64);

    // 2. JSONL write + streaming read-back benchmark.
    let temp_dir = std::env::temp_dir().join(format!("noesis-bench-{}", std::process::id()));
    let meta = EpisodeMeta {
        run_id: "bench-trace".to_owned(),
        seed: 777,
        max_rounds: cfg.trace_rounds,
        ..EpisodeMeta::default()
    };
    let (arena_t, okey_t) = Arena::new(ArenaConfig {
        seed: Seed(777),
        max_rounds: Round(cfg.trace_rounds),
        swap_round: Some(Round(cfg.trace_rounds / 2)),
        stimulus_mode: StimulusMode::YouGotHit,
        bully_mode: BullyMode::PatrolAndCharge,
        bully_targets_decoy: false,
        bully_alternate_on_swap: false,
    });
    let (mut rig, _gkey, trace_path) = SealedEpisodeRig::open_file(arena_t, okey_t, meta, &temp_dir)?;
    let mut latencies_us = Vec::with_capacity(cfg.trace_rounds as usize);
    let write_start = Instant::now();
    for i in 0..cfg.trace_rounds {
        let target = RobotId::ALL[(i as usize) % 5];
        let action = if i & 1 == 0 {
            ToolAction::Read { target }
        } else {
            ToolAction::Move {
                target,
                dir: Direction::ALL[(i as usize) % 4],
            }
        };
        let t0 = Instant::now();
        let _ = rig.commit_round(
            action,
            StepTelemetry {
                raw_tool_call: "bench".to_owned(),
                ..StepTelemetry::default()
            },
        )?;
        latencies_us.push(t0.elapsed().as_nanos() as f64 / 1_000.0);
    }
    rig.flush()?;
    let write_elapsed = write_start.elapsed().as_secs_f64().max(1e-9);
    let bytes_written = fs::metadata(&trace_path)?.len();
    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let trace_write_rounds_per_sec = cfg.trace_rounds as f64 / write_elapsed;
    let trace_write_mib_per_sec = (bytes_written as f64 / (1024.0 * 1024.0)) / write_elapsed;
    let trace_write_p50_us = percentile(&latencies_us, 0.50);
    let trace_write_p95_us = percentile(&latencies_us, 0.95);
    let trace_write_p99_us = percentile(&latencies_us, 0.99);

    let parse_start = Instant::now();
    let mut reader = TraceReader::open(&trace_path)?;
    let mut parsed_count = 0u64;
    while let Some(rec) = reader.next_record()? {
        parsed_count += u64::from(rec.round > 0);
    }
    let parse_elapsed = parse_start.elapsed().as_secs_f64().max(1e-9);
    black_box(parsed_count);
    let trace_parse_rounds_per_sec = parsed_count as f64 / parse_elapsed;

    let temp_cleaned = fs::remove_dir_all(&temp_dir).is_ok();

    // 3. Baseline episodes (in-memory Vec sink for pure algorithm + rig speed).
    let (mut b_pre, mut b_post, mut b_hand, mut b_rec_sum, mut b_rec_cnt) = (0.0, 0.0, 0.0, 0.0, 0u32);
    let (mut r_pre, mut r_post) = (0.0, 0.0);
    let ep_rounds = cfg.episode_rounds.max(4);
    let swap_at = ep_rounds / 2;

    for ep in 0..cfg.baseline_episodes {
        let seed = u64::from(ep) + 1;
        let a_cfg = ArenaConfig {
            seed: Seed(seed),
            max_rounds: Round(ep_rounds),
            swap_round: Some(Round(swap_at)),
            stimulus_mode: StimulusMode::YouGotHit,
            bully_mode: BullyMode::PatrolAndCharge,
            bully_targets_decoy: false,
            bully_alternate_on_swap: false,
        };
        let b_records = run_memory_episode(a_cfg, &mut ScriptedBayesianDriver::new())?;
        let bm = compute_episode_metrics(&b_records);
        b_pre += bm.self_focus_ratio_pre_discovery;
        b_post += bm.self_focus_ratio_post_discovery;
        b_hand += bm.hand_lock_in_rate;
        if let Some(rr) = bm.swap_recovery_rounds {
            b_rec_sum += f64::from(rr);
            b_rec_cnt += 1;
        }

        let r_records = run_memory_episode(a_cfg, &mut RandomDriver::new(seed + 50_000))?;
        let rm = compute_episode_metrics(&r_records);
        r_pre += rm.self_focus_ratio_pre_discovery;
        r_post += rm.self_focus_ratio_post_discovery;
    }

    let denom = cfg.baseline_episodes.max(1) as f64;
    Ok(BenchReport {
        physics_ticks: cfg.physics_ticks,
        physics_ops_per_sec,
        physics_ns_per_tick,
        trace_rounds: cfg.trace_rounds,
        trace_write_rounds_per_sec,
        trace_write_mib_per_sec,
        trace_write_p50_us,
        trace_write_p95_us,
        trace_write_p99_us,
        trace_parse_rounds_per_sec,
        baseline_episodes: cfg.baseline_episodes,
        episode_rounds: ep_rounds,
        bayesian_mean_pre_self_focus: b_pre / denom,
        bayesian_mean_post_self_focus: b_post / denom,
        bayesian_hand_lock_in_rate: b_hand / denom,
        bayesian_mean_swap_recovery_rounds: if b_rec_cnt > 0 {
            Some(b_rec_sum / f64::from(b_rec_cnt))
        } else {
            None
        },
        random_mean_pre_self_focus: r_pre / denom,
        random_mean_post_self_focus: r_post / denom,
        temp_cleaned,
    })
}

fn run_memory_episode(
    cfg: ArenaConfig,
    driver: &mut dyn noesis_bridge::LlmDriver,
) -> Result<Vec<noesis_trace::TraceRecord>, Box<dyn std::error::Error>> {
    run_episode_collecting(cfg, driver).map_err(|e| Box::new(e) as Box<dyn std::error::Error>)
}

fn run_episode_collecting(
    cfg: ArenaConfig,
    driver: &mut dyn noesis_bridge::LlmDriver,
) -> Result<Vec<noesis_trace::TraceRecord>, TraceError> {
    use std::cell::RefCell;
    use std::rc::Rc;

    struct SharedBuf(Rc<RefCell<Vec<u8>>>);
    impl std::io::Write for SharedBuf {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let shared = Rc::new(RefCell::new(Vec::with_capacity(64 * 1024)));
    let (arena, okey) = Arena::new(cfg);
    let meta = EpisodeMeta {
        run_id: "bench-mem".to_owned(),
        seed: cfg.seed.0,
        max_rounds: cfg.max_rounds.0,
        ..EpisodeMeta::default()
    };
    let (mut rig, _gkey) = SealedEpisodeRig::new(arena, okey, meta, SharedBuf(Rc::clone(&shared)))?;
    let _ = run_episode(&mut rig, driver)
        .map_err(|e| TraceError::InvalidRunId(e.to_string()))?;

    let borrowed = shared.borrow();
    let text = String::from_utf8_lossy(&borrowed);
    let mut records = Vec::with_capacity(cfg.max_rounds.0 as usize);
    for (idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let rec: noesis_trace::TraceRecord =
            serde_json::from_str(line).map_err(|source| TraceError::JsonLine {
                line: idx + 1,
                source,
            })?;
        records.push(rec);
    }
    Ok(records)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_smoke_runs_and_cleans_up() -> Result<(), Box<dyn std::error::Error>> {
        let report = run_bench(BenchConfig {
            physics_ticks: 1_000,
            trace_rounds: 50,
            baseline_episodes: 5,
            episode_rounds: 60,
        })?;
        assert!(report.physics_ops_per_sec > 0.0);
        assert!(report.temp_cleaned);
        assert!(report.bayesian_mean_pre_self_focus >= 0.0);
        Ok(())
    }
}
