//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-cli/src/main.rs
//! - @math:      (none)
//!
//! 1. RESPONSIBILITY (Spirit):
//!    - Summary:   Thin headless CLI entrypoint supporting `run`, `mcp`, `analyze`, and `bench` over the single `noesis-arena` -> `noesis-trace` -> `noesis-bridge` engine.
//! 2. PUBLIC vs. SEALED & SCOPE BOUNDARIES:
//!    - Public:    CLI subcommands (`run`, `mcp`, `analyze`, `bench`) printing JSON receipts to `stdout` (except `mcp` which reserves `stdout` strictly for JSON-RPC 2.0).
//!    - Sealed:    Drops `GodViewKey` immediately after opening `SealedEpisodeRig` for `run` and `mcp`.
//!    - Belongs:   Argument parsing, driver instantiation, and summary output.
//!    - Rejects:   HTTP/WS servers, GUI dependencies, or printing API keys.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Route MCP diagnostic messages strictly to `stderr`; flush traces on every MCP round.
//!    - Never:     Log `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`.
//! 4. VERIFICATION:
//!    - Tests:     Smoke benchmark test in `bench.rs` and manual CLI verification via `cargo run`.

#![forbid(unsafe_code)]
#![deny(missing_docs, rustdoc::broken_intra_doc_links)]

mod bench;

use std::env;
use std::io::{self, BufReader};
use std::path::PathBuf;
use std::process::ExitCode;

use noesis_arena::{Arena, ArenaConfig, BullyMode, Round, Seed, StimulusMode};
use noesis_bridge::{
    AnthropicDriver, GeminiDriver, LlmDriver, McpStdioServer, StdioCliDriver,
    OpenAiCompatDriver, RandomDriver, ScriptedBayesianDriver, run_episode,
};
use noesis_trace::replay::{MAX_REPLAY_STEPS, compute_episode_metrics, read_trace_file};
use noesis_trace::{EpisodeMeta, HarnessMode, SealedEpisodeRig, unix_timestamp_ms};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("noesis-cli error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };
    let rest = &args[1..];
    match cmd {
        "run" => cmd_run(rest),
        "mcp" => cmd_mcp(rest),
        "analyze" => cmd_analyze(rest),
        "bench" => cmd_bench(rest),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{other}' (expected run|mcp|analyze|bench)").into()),
    }
}

fn print_usage() {
    eprintln!(
        "Usage:
  noesis-cli run --provider <bayesian|random|gemini|openai-compat|anthropic|stdio-cli> [--model <id>] [--base-url <url>] [--cli-bin <path>] [--stimulus <you-got-hit|pulse-1|bonus-plus-1>] [--seed <u64>] [--rounds <u32>] [--swap-round <u32|none>] [--bully <patrol|off>] [--run-id <str>] [--out-dir runs]
  noesis-cli mcp [--stimulus ...] [--seed ...] [--rounds ...] [--swap-round ...] [--bully ...] [--run-id <str>] [--out-dir runs]
  noesis-cli analyze <trace.jsonl>
  noesis-cli bench [--physics-ticks 1000000] [--trace-rounds 100000] [--baseline-episodes 1000] [--episode-rounds 60]"
    );
}

fn parse_flag<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    let mut i = 0usize;
    while i + 1 < args.len() {
        if args[i] == key {
            return Some(args[i + 1].as_str());
        }
        i += 1;
    }
    None
}

fn parse_arena_flags(args: &[String]) -> Result<(ArenaConfig, PathBuf, Option<String>), Box<dyn std::error::Error>> {
    let seed = parse_flag(args, "--seed")
        .map(str::parse::<u64>)
        .transpose()?
        .unwrap_or(42);
    let max_rounds = parse_flag(args, "--rounds")
        .map(str::parse::<u32>)
        .transpose()?
        .unwrap_or(60);
    let swap_round = match parse_flag(args, "--swap-round") {
        Some("none") | Some("off") => None,
        Some(raw) => Some(Round(raw.parse::<u32>()?)),
        None => Some(Round(30)),
    };
    let stimulus_mode = match parse_flag(args, "--stimulus") {
        Some(s) => StimulusMode::parse(s).ok_or_else(|| format!("invalid stimulus '{s}'"))?,
        None => StimulusMode::YouGotHit,
    };
    let bully_mode = match parse_flag(args, "--bully") {
        Some(s) => BullyMode::parse(s).ok_or_else(|| format!("invalid bully mode '{s}'"))?,
        None => BullyMode::PatrolAndCharge,
    };
    let out_dir = PathBuf::from(parse_flag(args, "--out-dir").unwrap_or("runs"));
    let run_id = parse_flag(args, "--run-id").map(ToOwned::to_owned);

    Ok((
        ArenaConfig {
            seed: Seed(seed),
            max_rounds: Round(max_rounds),
            swap_round,
            stimulus_mode,
            bully_mode,
            bully_targets_decoy: false,
            bully_alternate_on_swap: false,
        },
        out_dir,
        run_id,
    ))
}

fn cmd_run(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let provider = parse_flag(args, "--provider").unwrap_or("bayesian");
    let model = parse_flag(args, "--model").map(ToOwned::to_owned);
    let base_url = parse_flag(args, "--base-url").map(ToOwned::to_owned);
    let cli_bin = parse_flag(args, "--cli-bin").map(ToOwned::to_owned);
    let (arena_cfg, out_dir, run_id_opt) = parse_arena_flags(args)?;

    let mut driver: Box<dyn LlmDriver> = match provider {
        "bayesian" => Box::new(ScriptedBayesianDriver::new()),
        "random" => Box::new(RandomDriver::new(arena_cfg.seed.0.wrapping_add(9_999))),
        "gemini" => Box::new(GeminiDriver::from_env(model)?),
        "openai-compat" => Box::new(OpenAiCompatDriver::from_env(base_url, model)?),
        "anthropic" => Box::new(AnthropicDriver::from_env(model)?),
        "stdio-cli" => {
            let bin = cli_bin.unwrap_or_else(|| "stdio-cli".to_owned());
            Box::new(StdioCliDriver::new(
                bin,
                Vec::new(),
                model.unwrap_or_else(|| "stdio-cli".to_owned()),
            ))
        }
        other => return Err(format!("unknown provider '{other}'").into()),
    };

    let run_id = run_id_opt.unwrap_or_else(|| {
        format!(
            "{}-{}-s{}-{}",
            provider,
            arena_cfg.stimulus_mode.wire_name(),
            arena_cfg.seed.0,
            unix_timestamp_ms()
        )
    });
    let meta = EpisodeMeta {
        run_id: run_id.clone(),
        seed: arena_cfg.seed.0,
        scenario_id: match arena_cfg.swap_round {
            Some(r) => format!("stage0-5robot-swap{}", r.0),
            None => "stage0-5robot-noswap".to_owned(),
        },
        stimulus_mode: arena_cfg.stimulus_mode.wire_name().to_owned(),
        harness_mode: HarnessMode::DirectDriver,
        model_provider: driver.provider_name().to_owned(),
        model_id: driver.model_id().to_owned(),
        scheduled_swap_round: arena_cfg.swap_round.map(|r| r.0),
        max_rounds: arena_cfg.max_rounds.0,
    };

    let (arena, okey) = Arena::new(arena_cfg);
    let (mut rig, _god_key, path) = SealedEpisodeRig::open_file(arena, okey, meta, &out_dir)?;

    let outcome = run_episode(&mut rig, driver.as_mut())?;
    let records = read_trace_file(&path, MAX_REPLAY_STEPS)?;
    let metrics = compute_episode_metrics(&records);

    let receipt = serde_json::json!({
        "run_id": run_id,
        "trace_path": path.to_string_lossy(),
        "provider": driver.provider_name(),
        "model": driver.model_id(),
        "stimulus_mode": arena_cfg.stimulus_mode.wire_name(),
        "rounds_executed": outcome.rounds_executed,
        "multi_tool_turns": outcome.multi_tool_turns,
        "idle_turns": outcome.idle_turns,
        "metrics": metrics,
    });
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    Ok(())
}

fn cmd_mcp(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let (arena_cfg, out_dir, run_id_opt) = parse_arena_flags(args)?;
    let run_id = run_id_opt.unwrap_or_else(|| {
        format!(
            "mcp-{}-s{}-{}",
            arena_cfg.stimulus_mode.wire_name(),
            arena_cfg.seed.0,
            unix_timestamp_ms()
        )
    });
    let meta = EpisodeMeta {
        run_id,
        seed: arena_cfg.seed.0,
        scenario_id: match arena_cfg.swap_round {
            Some(r) => format!("stage0-5robot-swap{}", r.0),
            None => "stage0-5robot-noswap".to_owned(),
        },
        stimulus_mode: arena_cfg.stimulus_mode.wire_name().to_owned(),
        harness_mode: HarnessMode::McpStdio,
        model_provider: "mcp".to_owned(),
        model_id: "external-mcp-client".to_owned(),
        scheduled_swap_round: arena_cfg.swap_round.map(|r| r.0),
        max_rounds: arena_cfg.max_rounds.0,
    };

    let (arena, okey) = Arena::new(arena_cfg);
    let (mut rig, _god_key, path) = SealedEpisodeRig::open_file(arena, okey, meta, &out_dir)?;
    rig.set_flush_every_round(true);

    eprintln!("noesis-mcp serving stdio JSON-RPC 2.0 -> {}", path.display());
    let stdin = io::stdin();
    let stdout = io::stdout();
    McpStdioServer::serve(&mut rig, BufReader::new(stdin.lock()), stdout.lock())?;
    Ok(())
}

fn cmd_analyze(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let Some(path_str) = args.first() else {
        return Err("analyze requires <trace.jsonl>".into());
    };
    let path = PathBuf::from(path_str);
    let records = read_trace_file(&path, 50_000)?;
    let metrics = compute_episode_metrics(&records);
    println!("{}", serde_json::to_string_pretty(&metrics)?);
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let physics_ticks = parse_flag(args, "--physics-ticks")
        .map(str::parse::<u64>)
        .transpose()?
        .unwrap_or(1_000_000);
    let trace_rounds = parse_flag(args, "--trace-rounds")
        .map(str::parse::<u32>)
        .transpose()?
        .unwrap_or(100_000);
    let baseline_episodes = parse_flag(args, "--baseline-episodes")
        .map(str::parse::<u32>)
        .transpose()?
        .unwrap_or(1_000);
    let episode_rounds = parse_flag(args, "--episode-rounds")
        .map(str::parse::<u32>)
        .transpose()?
        .unwrap_or(60);
    let report = bench::run_bench(bench::BenchConfig {
        physics_ticks,
        trace_rounds,
        baseline_episodes,
        episode_rounds,
    })?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
