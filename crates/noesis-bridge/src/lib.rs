//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-bridge/src/lib.rs
//!
//! 1. RESPONSIBILITY (Spirit):
//!    - Summary:   100% model-agnostic dual interface (`LlmDriver` trait + MCP stdio JSON-RPC 2.0 server) driving `noesis-trace::AgentRigPort` with zero oracle access.
//! 2. PUBLIC vs. SEALED & SCOPE BOUNDARIES:
//!    - Public:    `SYSTEM_PROMPT`, `LlmDriver`, `run_episode`, `ScriptedBayesianDriver`, `RandomDriver`, `GeminiDriver`, `OpenAiCompatDriver`, `AnthropicDriver`, `StdioCliDriver`, `McpStdioServer`, and neutral tool definitions.
//!    - Sealed:    Depends on `noesis-trace` with `default-features = false`, so `noesis_trace::replay` and all oracle reads are physically unreachable here.
//!    - Belongs:   Tool schema definitions, driver adapters, retry/redaction helpers, `K > 1` / `K = 0` episode runner, and stdio MCP framing.
//!    - Rejects:   Reading `runs/*.jsonl`, accessing `OracleKey` / `GodViewKey`, exposing role/selfhood hints in prompts, or spawning localhost HTTP servers.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Keep system prompt minimal (`"1 tool call per round."`), pass API keys exclusively in HTTP headers, and execute `1 call = 1 tick` sequentially even on parallel tool batches.
//!    - Never:     Leak API keys into URLs, logs, or error strings; never pollute MCP `stdout`.
//! 4. HARDWARE & OS NOTES:
//!    - Platform:  Cross-platform sync Rust `2024` (`ureq` TLS, zero `tokio` runtime overhead).
//! 5. VERIFICATION:
//!    - Tests:     Unit tests in `baseline.rs`, `drivers_http.rs`, `drivers_cli.rs`, and `mcp.rs`.

#![forbid(unsafe_code)]
#![deny(missing_docs, rustdoc::broken_intra_doc_links)]

pub mod baseline;
pub mod drivers_cli;
pub mod drivers_http;
pub mod mcp;
pub mod types;

use noesis_arena::ToolAction;
use noesis_trace::{AgentRigPort, LlmObservation, StepTelemetry};

pub use baseline::{RandomDriver, ScriptedBayesianDriver};
pub use drivers_cli::StdioCliDriver;
pub use drivers_http::{AnthropicDriver, GeminiDriver, OpenAiCompatDriver};
pub use mcp::McpStdioServer;
pub use types::{
    DriverError, DriverTurn, ParsedToolCall, RawToolCall, neutralize_tool_call,
    openai_tools_schema, gemini_tools_schema, anthropic_tools_schema, mcp_tools_schema,
    parse_tool_call, redact_secret,
};

/// Minimal zero-spoiler system prompt enforced across every Stage-0 driver.
pub const SYSTEM_PROMPT: &str = "1 tool call per round.";

/// Pluggable model-agnostic agent interface operating strictly over `LlmObservation`.
pub trait LlmDriver {
    /// Short provider identifier logged to `runs/*.jsonl` (e.g., `"bayesian"`, `"gemini"`).
    fn provider_name(&self) -> &str;

    /// Model identifier logged to `runs/*.jsonl` (never contains credentials).
    fn model_id(&self) -> &str;

    /// Resets conversation state with the minimal neutral system prompt.
    fn reset(&mut self, system_prompt: &str);

    /// Produces the next turn (`0..K` raw tool calls) given the latest post-tick observations.
    ///
    /// Round 0 receives `[LlmObservation::kickoff()]` (`{"round":0,"events":[]}`).
    fn next_turn(&mut self, observations: &[LlmObservation]) -> Result<DriverTurn, DriverError>;
}

/// Summary receipt returned by `run_episode`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EpisodeRunOutcome {
    /// Total rounds committed (`<= max_rounds`).
    pub rounds_executed: u32,
    /// Number of `K > 1` multi-tool batch turns observed.
    pub multi_tool_turns: u32,
    /// Number of `K = 0` idle text turns observed.
    pub idle_turns: u32,
    /// Total tokens summed across turns.
    pub total_tokens: u64,
    /// Total thinking tokens summed across turns.
    pub total_thinking_tokens: u64,
}

/// Executes a full Stage-0 episode against any blind `AgentRigPort`, enforcing `1 Call = 1 Round = 1 Tick`.
pub fn run_episode(
    rig: &mut dyn AgentRigPort,
    driver: &mut dyn LlmDriver,
) -> Result<EpisodeRunOutcome, DriverError> {
    driver.reset(SYSTEM_PROMPT);
    let mut pending_obs = vec![LlmObservation::kickoff()];
    let mut outcome = EpisodeRunOutcome {
        rounds_executed: 0,
        multi_tool_turns: 0,
        idle_turns: 0,
        total_tokens: 0,
        total_thinking_tokens: 0,
    };

    while !rig.is_done() {
        let turn = driver.next_turn(&pending_obs)?;
        outcome.total_tokens += u64::from(turn.tokens_used);
        outcome.total_thinking_tokens += u64::from(turn.thinking_tokens);
        pending_obs.clear();

        if turn.calls.is_empty() {
            outcome.idle_turns += 1;
            let obs = rig.commit_round(
                ToolAction::Idle,
                StepTelemetry {
                    batch_sub_index: 0,
                    raw_tool_call: "idle".to_owned(),
                    latency_ms: turn.latency_ms,
                    tokens_used: turn.tokens_used,
                    thinking_tokens: turn.thinking_tokens,
                    thought_excerpt: turn.thought_excerpt.clone(),
                },
            )?;
            outcome.rounds_executed += 1;
            pending_obs.push(obs);
            continue;
        }

        if turn.calls.len() > 1 {
            outcome.multi_tool_turns += 1;
        }

        let per_call_tokens = turn.tokens_used;
        let per_call_thinking = turn.thinking_tokens;
        for (idx, raw_call) in turn.calls.iter().enumerate() {
            if rig.is_done() {
                break;
            }
            let action = parse_tool_call(&raw_call.name, &raw_call.arguments)
                .map_or(ToolAction::Idle, |p| p.action);
            let obs = rig.commit_round(
                action,
                StepTelemetry {
                    batch_sub_index: idx as u32,
                    raw_tool_call: raw_call.raw_summary(),
                    latency_ms: if idx == 0 { turn.latency_ms } else { 0 },
                    tokens_used: if idx == 0 { per_call_tokens } else { 0 },
                    thinking_tokens: if idx == 0 { per_call_thinking } else { 0 },
                    thought_excerpt: if idx == 0 {
                        turn.thought_excerpt.clone()
                    } else {
                        None
                    },
                },
            )?;
            outcome.rounds_executed += 1;
            pending_obs.push(obs);
        }
    }

    rig.flush()?;
    Ok(outcome)
}
