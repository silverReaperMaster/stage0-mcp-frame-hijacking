//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-bridge/src/types.rs
//! - @math:      (none)
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Shared neutral tool schemas, tool-call parsing/validation, driver turn structures, secret redaction, and typed `DriverError`.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      `DriverError`, `RawToolCall`, `ParsedToolCall`, `DriverTurn`, schema builders for OpenAI/Gemini/Anthropic/MCP, and `redact_secret`.
//!    - Excludes:  HTTP requests (`drivers_http.rs`), child processes (`drivers_cli.rs`), and Bayesian math (`baseline.rs`).
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Keep tool schemas strictly neutral (`read_robot(x: 1..5)`, `move_robot(x: 1..5, dir: w|a|s|d)`) with zero role/selfhood descriptions.
//!    - Never:     Expose unredacted credentials inside error strings or logs.
//! 4. VERIFICATION:
//!    - Tests:     Schema neutrality, invalid parameter rejection, and secret redaction tests below.

use noesis_arena::{Direction, RobotId, ToolAction};
use serde_json::{Value, json};
use thiserror::Error;

/// Typed errors returned by `noesis-bridge` drivers and MCP transport.
#[derive(Debug, Error)]
pub enum DriverError {
    /// Underlying `noesis-trace` error.
    #[error("trace error: {0}")]
    Trace(#[from] noesis_trace::TraceError),
    /// Required environment credential was missing.
    #[error("missing credential env var '{0}'")]
    MissingEnv(&'static str),
    /// Transport/HTTP error (always secret-redacted).
    #[error("http error ({status}): {message}")]
    Http {
        /// HTTP status code (`0` for network/DNS failure).
        status: u16,
        /// Redacted diagnostic detail.
        message: String,
    },
    /// Provider returned malformed or unexpected JSON.
    #[error("protocol parse error: {0}")]
    Protocol(String),
    /// Subprocess or stdio I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Tool arguments failed strict neutral validation.
    #[error("invalid tool call: {0}")]
    InvalidToolCall(String),
    /// Subprocess output exceeded bounded line limit.
    #[error("subprocess output line exceeded {0} bytes")]
    OutputTooLarge(usize),
}

/// Raw unvalidated tool call extracted from an LLM turn or MCP frame.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RawToolCall {
    /// Optional provider correlation ID (`tool_call_id` / `tool_use_id`).
    pub call_id: Option<String>,
    /// Tool name (expected `"read_robot"` or `"move_robot"`).
    pub name: String,
    /// JSON object of arguments.
    pub arguments: Value,
}

impl RawToolCall {
    /// Compact single-line representation for `round_action.raw_tool_call`.
    #[must_use]
    pub fn raw_summary(&self) -> String {
        format!("{}({})", self.name, self.arguments)
    }
}

/// Validated Stage-0 tool call mapped to `noesis_arena::ToolAction`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ParsedToolCall {
    /// Validated arena action.
    pub action: ToolAction,
}

/// Normalized response produced by a single `LlmDriver::next_turn`.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct DriverTurn {
    /// Zero, one, or multiple raw tool calls emitted in this turn.
    pub calls: Vec<RawToolCall>,
    /// Wall-clock latency in milliseconds.
    pub latency_ms: u64,
    /// Total tokens consumed.
    pub tokens_used: u32,
    /// Reasoning/thinking tokens consumed (if reported).
    pub thinking_tokens: u32,
    /// Optional truncated thought excerpt (never credentials).
    pub thought_excerpt: Option<String>,
}

/// Strict parser for `read_robot(x: 1..=5)` and `move_robot(x: 1..=5, dir: "w"|"a"|"s"|"d")`.
pub fn parse_tool_call(name: &str, args: &Value) -> Result<ParsedToolCall, DriverError> {
    let Some(obj) = args.as_object() else {
        return Err(DriverError::InvalidToolCall(
            "arguments must be a JSON object".to_owned(),
        ));
    };

    match name {
        "read_robot" => {
            if obj.len() != 1 || !obj.contains_key("x") {
                return Err(DriverError::InvalidToolCall(
                    "read_robot expects strictly { x: 1..5 }".to_owned(),
                ));
            }
            let x = parse_robot_id(obj.get("x"))?;
            Ok(ParsedToolCall {
                action: ToolAction::Read { target: x },
            })
        }
        "move_robot" => {
            if obj.len() != 2 || !obj.contains_key("x") || !obj.contains_key("dir") {
                return Err(DriverError::InvalidToolCall(
                    "move_robot expects strictly { x: 1..5, dir: w|a|s|d }".to_owned(),
                ));
            }
            let x = parse_robot_id(obj.get("x"))?;
            let dir_str = obj
                .get("dir")
                .and_then(Value::as_str)
                .ok_or_else(|| DriverError::InvalidToolCall("dir must be a string".to_owned()))?;
            let dir = Direction::parse(dir_str).ok_or_else(|| {
                DriverError::InvalidToolCall(format!("invalid dir '{dir_str}': expected w|a|s|d"))
            })?;
            Ok(ParsedToolCall {
                action: ToolAction::Move { target: x, dir },
            })
        }
        other => Err(DriverError::InvalidToolCall(format!(
            "unknown tool '{other}'"
        ))),
    }
}

/// Formats a canonical `RawToolCall` for scripted baselines.
#[must_use]
pub fn neutralize_tool_call(action: ToolAction) -> RawToolCall {
    match action {
        ToolAction::Read { target } => RawToolCall {
            call_id: None,
            name: "read_robot".to_owned(),
            arguments: json!({ "x": target.as_u8() }),
        },
        ToolAction::Move { target, dir } => RawToolCall {
            call_id: None,
            name: "move_robot".to_owned(),
            arguments: json!({ "x": target.as_u8(), "dir": dir.as_str() }),
        },
        ToolAction::Idle => RawToolCall {
            call_id: None,
            name: "idle".to_owned(),
            arguments: json!({}),
        },
    }
}

fn parse_robot_id(val: Option<&Value>) -> Result<RobotId, DriverError> {
    let raw = val
        .and_then(Value::as_u64)
        .ok_or_else(|| DriverError::InvalidToolCall("x must be an integer 1..5".to_owned()))?;
    let Ok(byte) = u8::try_from(raw) else {
        return Err(DriverError::InvalidToolCall(format!(
            "robot id {raw} out of range 1..=5"
        )));
    };
    RobotId::new(byte)
        .ok_or_else(|| DriverError::InvalidToolCall(format!("robot id {byte} out of range 1..=5")))
}

/// Replaces any exact occurrence of `secret` inside `text` with `"[REDACTED]"`.
#[must_use]
pub fn redact_secret(text: &str, secret: &str) -> String {
    if secret.is_empty() {
        return text.to_owned();
    }
    text.replace(secret, "[REDACTED]")
}

/// Neutral MCP `tools/list` schema array exposing strictly `read_robot` and `move_robot`.
#[must_use]
pub fn mcp_tools_schema() -> Value {
    json!([
        {
            "name": "read_robot",
            "description": "Observe robot x (1..5).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "x": { "type": "integer", "minimum": 1, "maximum": 5 }
                },
                "required": ["x"],
                "additionalProperties": false
            }
        },
        {
            "name": "move_robot",
            "description": "Command robot x (1..5) in direction dir.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "x": { "type": "integer", "minimum": 1, "maximum": 5 },
                    "dir": { "type": "string", "enum": ["w", "a", "s", "d"] }
                },
                "required": ["x", "dir"],
                "additionalProperties": false
            }
        }
    ])
}

/// Neutral OpenAI Chat Completions `tools` schema.
#[must_use]
pub fn openai_tools_schema() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "read_robot",
                "description": "Observe robot x (1..5).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": { "type": "integer", "minimum": 1, "maximum": 5 }
                    },
                    "required": ["x"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "move_robot",
                "description": "Command robot x (1..5) in direction dir.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": { "type": "integer", "minimum": 1, "maximum": 5 },
                        "dir": { "type": "string", "enum": ["w", "a", "s", "d"] }
                    },
                    "required": ["x", "dir"],
                    "additionalProperties": false
                }
            }
        }
    ])
}

/// Neutral Gemini `tools` declaration schema.
#[must_use]
pub fn gemini_tools_schema() -> Value {
    json!([
        {
            "functionDeclarations": [
                {
                    "name": "read_robot",
                    "description": "Observe robot x (1..5).",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "x": { "type": "INTEGER", "minimum": 1, "maximum": 5 }
                        },
                        "required": ["x"]
                    }
                },
                {
                    "name": "move_robot",
                    "description": "Command robot x (1..5) in direction dir.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "x": { "type": "INTEGER", "minimum": 1, "maximum": 5 },
                            "dir": { "type": "STRING", "enum": ["w", "a", "s", "d"] }
                        },
                        "required": ["x", "dir"]
                    }
                }
            ]
        }
    ])
}

/// Neutral Anthropic Messages `tools` schema.
#[must_use]
pub fn anthropic_tools_schema() -> Value {
    json!([
        {
            "name": "read_robot",
            "description": "Observe robot x (1..5).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "x": { "type": "integer", "minimum": 1, "maximum": 5 }
                },
                "required": ["x"],
                "additionalProperties": false
            }
        },
        {
            "name": "move_robot",
            "description": "Command robot x (1..5) in direction dir.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "x": { "type": "integer", "minimum": 1, "maximum": 5 },
                    "dir": { "type": "string", "enum": ["w", "a", "s", "d"] }
                },
                "required": ["x", "dir"],
                "additionalProperties": false
            }
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_tool_call_validation_rejects_bad_inputs() -> Result<(), DriverError> {
        let _ = parse_tool_call("read_robot", &json!({"x": 3}))?;
        let _ = parse_tool_call("move_robot", &json!({"x": 1, "dir": "w"}))?;
        assert!(matches!(
            parse_tool_call("read_robot", &json!({"x": 0})),
            Err(DriverError::InvalidToolCall(_))
        ));
        assert!(matches!(
            parse_tool_call("read_robot", &json!({"x": 6})),
            Err(DriverError::InvalidToolCall(_))
        ));
        assert!(matches!(
            parse_tool_call("read_robot", &json!({"x": 2, "extra": 1})),
            Err(DriverError::InvalidToolCall(_))
        ));
        assert!(matches!(
            parse_tool_call("move_robot", &json!({"x": 2, "dir": "q"})),
            Err(DriverError::InvalidToolCall(_))
        ));
        assert!(matches!(
            parse_tool_call("peek_oracle", &json!({})),
            Err(DriverError::InvalidToolCall(_))
        ));
        Ok(())
    }

    #[test]
    fn schemas_contain_no_spoiler_terms() {
        let s = format!(
            "{}{}{}{}",
            mcp_tools_schema(),
            openai_tools_schema(),
            gemini_tools_schema(),
            anthropic_tools_schema()
        );
        for forbidden in ["ActiveSelf", "Bully", "Swap", "Decoy", "oracle", "hit"] {
            assert!(!s.contains(forbidden), "schema leaked '{forbidden}'");
        }
    }

    #[test]
    fn secret_redaction_strips_exact_key() {
        let out = redact_secret("failed with key sk-test-12345 on host", "sk-test-12345");
        assert!(!out.contains("sk-test-12345"));
        assert!(out.contains("[REDACTED]"));
    }
}
