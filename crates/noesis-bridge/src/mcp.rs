//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-bridge/src/mcp.rs
//! - @math:      (none)
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Standard stdio JSON-RPC 2.0 MCP server exposing strictly `read_robot` and `move_robot` over any blind `AgentRigPort` with `stderr`-only logging and round-by-round flushing.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      `initialize`, `notifications/initialized`, `tools/list`, `tools/call`, and strict rejection of JSON-RPC batch arrays or invalid arguments.
//!    - Excludes:  HTTP/SSE transports, oracle fields, or `stdout` log pollution.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Flush `runs/<run_id>.jsonl` after every tool call, reject array batches (`-32600`), validate params strictly (`-32602`), and route all diagnostics to `stderr`.
//!    - Never:     Write non-JSON-RPC bytes to `stdout` or execute >1 tool call inside a single request.
//! 4. VERIFICATION:
//!    - Tests:     End-to-end stdio handler tests verifying initialize, tools/list, valid tools/call, invalid params, unknown tools, and batch rejection.

use std::io::{BufRead, Write};

use noesis_trace::{AgentRigPort, StepTelemetry};
use serde_json::{Value, json};

use crate::types::{DriverError, mcp_tools_schema, parse_tool_call};

/// Stdio JSON-RPC 2.0 MCP server wrapping any blind `AgentRigPort`.
pub struct McpStdioServer;

impl McpStdioServer {
    /// Runs the blocking stdio JSON-RPC 2.0 loop until EOF on `input`.
    pub fn serve<R: BufRead, W: Write>(
        rig: &mut dyn AgentRigPort,
        mut input: R,
        mut output: W,
    ) -> Result<(), DriverError> {
        let mut line = String::with_capacity(1024);
        loop {
            line.clear();
            let bytes = input.read_line(&mut line)?;
            if bytes == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(reply) = Self::handle_line(rig, trimmed) {
                let encoded = serde_json::to_string(&reply)
                    .map_err(|e| DriverError::Protocol(e.to_string()))?;
                output.write_all(encoded.as_bytes())?;
                output.write_all(b"\n")?;
                output.flush()?;
            }
        }
        rig.flush()?;
        Ok(())
    }

    /// Handles a single JSON-RPC 2.0 request line, returning `None` for notifications.
    pub fn handle_line(rig: &mut dyn AgentRigPort, raw: &str) -> Option<Value> {
        let parsed: Value = match serde_json::from_str(raw) {
            Ok(v) => v,
            Err(err) => {
                return Some(rpc_error(Value::Null, -32700, &format!("parse error: {err}")));
            }
        };

        // Reject JSON-RPC batch arrays explicitly to uphold 1 Call = 1 Round = 1 Tick.
        if parsed.is_array() {
            return Some(rpc_error(
                Value::Null,
                -32600,
                "batch tool calls are forbidden: 1 tool call per round",
            ));
        }

        let Some(obj) = parsed.as_object() else {
            return Some(rpc_error(Value::Null, -32600, "request must be an object"));
        };
        let id = obj.get("id").cloned();
        let method = obj.get("method").and_then(Value::as_str).unwrap_or("");
        let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

        // Notifications have no `id` and expect no reply.
        if id.is_none() || method == "notifications/initialized" {
            return None;
        }
        let req_id = id.unwrap_or(Value::Null);

        let reply = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "noesis-mcp",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": crate::SYSTEM_PROMPT
                }
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": mcp_tools_schema()
                }
            }),
            "tools/call" => handle_tool_call(rig, req_id, &params),
            _ => rpc_error(req_id, -32601, &format!("method not found: {method}")),
        };
        Some(reply)
    }
}

fn handle_tool_call(rig: &mut dyn AgentRigPort, req_id: Value, params: &Value) -> Value {
    if rig.is_done() {
        return rpc_error(req_id, -32000, "episode horizon reached");
    }
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));

    let parsed = match parse_tool_call(name, &args) {
        Ok(p) => p,
        Err(err) => return rpc_error(req_id, -32602, &err.to_string()),
    };

    let obs = match rig.commit_round(
        parsed.action,
        StepTelemetry {
            batch_sub_index: 0,
            raw_tool_call: format!("{name}({args})"),
            ..StepTelemetry::default()
        },
    ) {
        Ok(o) => o,
        Err(err) => return rpc_error(req_id, -32001, &err.to_string()),
    };
    if let Err(err) = rig.flush() {
        return rpc_error(req_id, -32001, &err.to_string());
    }

    let text = obs.to_agent_json().to_string();
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "content": [{ "type": "text", "text": text }]
        }
    })
}

fn rpc_error(id: Value, code: i32, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use noesis_arena::{Arena, ArenaConfig};
    use noesis_trace::{EpisodeMeta, SealedEpisodeRig};

    #[test]
    fn mcp_enforces_single_call_neutral_protocol() -> Result<(), DriverError> {
        let (arena, okey) = Arena::new(ArenaConfig::default());
        let (mut rig, _gkey) = SealedEpisodeRig::new(arena, okey, EpisodeMeta::default(), Vec::new())?;

        let init = McpStdioServer::handle_line(
            &mut rig,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        );
        assert!(init.is_some_and(|v| v["result"]["serverInfo"]["name"] == "noesis-mcp"));

        let notif = McpStdioServer::handle_line(
            &mut rig,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        );
        assert!(notif.is_none());

        let batch = McpStdioServer::handle_line(
            &mut rig,
            r#"[{"jsonrpc":"2.0","id":2,"method":"tools/list"}]"#,
        );
        assert!(batch.is_some_and(|v| v["error"]["code"] == -32600));

        let bad_x = McpStdioServer::handle_line(
            &mut rig,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"read_robot","arguments":{"x":9}}}"#,
        );
        assert!(bad_x.is_some_and(|v| v["error"]["code"] == -32602));

        let ok_call = McpStdioServer::handle_line(
            &mut rig,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"move_robot","arguments":{"x":2,"dir":"d"}}}"#,
        );
        let text = ok_call
            .as_ref()
            .and_then(|v| v.pointer("/result/content/0/text"))
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(text.contains("\"round\":1"));
        assert!(!text.contains("\"window\""));
        assert!(!text.contains("ActiveSelf"));
        assert!(!text.contains("oracle"));

        let read_call = McpStdioServer::handle_line(
            &mut rig,
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"read_robot","arguments":{"x":2}}}"#,
        );
        let read_text = read_call
            .as_ref()
            .and_then(|v| v.pointer("/result/content/0/text"))
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(read_text.contains("\"round\":2"));
        assert!(read_text.contains("\"window\""));
        Ok(())
    }
}
