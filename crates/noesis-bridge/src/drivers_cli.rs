//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-bridge/src/drivers_cli.rs
//! - @math:      (none)
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Warm `stdin`/`stdout` subprocess adapter (`StdioCliDriver`) with bounded chunk reads, automatic `n\n` rejection on newline-free `Allow? [y/N]: ` prompts, `<think>` stripping, and RAII `Drop` `kill() + wait()`.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      Child process lifecycle, bounded stdout scanning, stderr draining thread, and JSON tool-call extraction.
//!    - Excludes:  Direct modification of external CLI binaries or oracle access.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Enforce `MAX_LINE_BYTES`, auto-deny consent prompts without hanging on missing newlines, and always reap the child in `Drop`.
//!    - Never:     Leave orphaned child processes or allocate unbounded stdout buffers.
//! 4. VERIFICATION:
//!    - Tests:     `<think>` stripping, consent-prompt detection, and JSON tool-call extraction unit tests below.

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::thread;
use std::time::Instant;

use noesis_trace::LlmObservation;
use serde_json::Value;

use crate::LlmDriver;
use crate::types::{DriverError, DriverTurn, RawToolCall};

/// Hard ceiling on buffered subprocess output per turn (`1 MiB`).
pub const MAX_LINE_BYTES: usize = 1024 * 1024;

/// Warm `stdin`/`stdout` CLI adapter for any compatible line-oriented LLM CLI).
pub struct StdioCliDriver {
    program: String,
    args: Vec<String>,
    model_label: String,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout: Option<ChildStdout>,
    system_prompt: String,
}

impl StdioCliDriver {
    /// Configures a CLI driver targeting `program` with `args`. Process spawns lazily on first turn.
    #[must_use]
    pub fn new(program: String, args: Vec<String>, model_label: String) -> Self {
        Self {
            program,
            args,
            model_label,
            child: None,
            stdin: None,
            stdout: None,
            system_prompt: crate::SYSTEM_PROMPT.to_owned(),
        }
    }

    fn ensure_spawned(&mut self) -> Result<(), DriverError> {
        if self.child.is_some() {
            return Ok(());
        }
        let mut child = Command::new(&self.program)
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        if let Some(stderr) = child.stderr.take() {
            // Drain stderr asynchronously so pipes never deadlock.
            let _ = thread::Builder::new()
                .name("noesis-cli-stderr".to_owned())
                .spawn(move || {
                    let reader = BufReader::new(stderr);
                    for _line in reader.lines().take(512) {}
                });
        }
        self.stdin = stdin;
        self.stdout = stdout;
        self.child = Some(child);
        Ok(())
    }

    fn shutdown(&mut self) {
        self.stdin.take();
        self.stdout.take();
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for StdioCliDriver {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl LlmDriver for StdioCliDriver {
    fn provider_name(&self) -> &str {
        "stdio-cli"
    }

    fn model_id(&self) -> &str {
        &self.model_label
    }

    fn reset(&mut self, system_prompt: &str) {
        self.shutdown();
        self.system_prompt = system_prompt.to_owned();
    }

    fn next_turn(&mut self, observations: &[LlmObservation]) -> Result<DriverTurn, DriverError> {
        self.ensure_spawned()?;
        let start = Instant::now();
        let obs_json = observations
            .last()
            .map(|o| o.to_agent_json().to_string())
            .unwrap_or_else(|| LlmObservation::kickoff().to_agent_json().to_string());
        let prompt = format!(
            "{} Reply with JSON {{\"name\":\"read_robot\",\"args\":{{\"x\":1}}}} or {{\"name\":\"move_robot\",\"args\":{{\"x\":1,\"dir\":\"d\"}}}}. Obs: {obs_json}\n",
            self.system_prompt
        );

        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| DriverError::Protocol("child stdin unavailable".to_owned()))?;
        stdin.write_all(prompt.as_bytes())?;
        stdin.flush()?;

        let stdout = self
            .stdout
            .as_mut()
            .ok_or_else(|| DriverError::Protocol("child stdout unavailable".to_owned()))?;

        let mut buf = Vec::with_capacity(4096);
        let mut chunk = [0u8; 4096];
        loop {
            let n = stdout.read(&mut chunk)?;
            if n == 0 {
                break;
            }
            if buf.len() + n > MAX_LINE_BYTES {
                return Err(DriverError::OutputTooLarge(MAX_LINE_BYTES));
            }
            buf.extend_from_slice(&chunk[..n]);

            // Handle newline-free interactive consent prompts cleanly.
            if is_consent_prompt(&buf) {
                stdin.write_all(b"n\n")?;
                stdin.flush()?;
                buf.clear();
                continue;
            }

            if buf.contains(&b'\n') {
                let text = String::from_utf8_lossy(&buf);
                let (stripped, _thought) = strip_think_blocks(&text);
                if extract_tool_call(&stripped).is_some() || stripped.trim().starts_with('{') {
                    break;
                }
                buf.clear();
            }
        }

        let raw_text = String::from_utf8_lossy(&buf);
        let (clean, thought_excerpt) = strip_think_blocks(&raw_text);
        let calls = extract_tool_call(&clean).into_iter().collect();
        Ok(DriverTurn {
            calls,
            latency_ms: start.elapsed().as_millis() as u64,
            tokens_used: 0,
            thinking_tokens: 0,
            thought_excerpt,
        })
    }
}

/// Detects newline-free CLI tool consent prompts such as `"Allow? [y/N]: "`.
#[must_use]
pub fn is_consent_prompt(bytes: &[u8]) -> bool {
    let tail = if bytes.len() > 64 {
        &bytes[bytes.len() - 64..]
    } else {
        bytes
    };
    let s = String::from_utf8_lossy(tail);
    let trimmed = s.trim_end();
    trimmed.ends_with("[y/N]:") || trimmed.ends_with("Allow? [y/N]")
}

/// Removes `<think>...</think>` blocks and returns `(visible_text, optional_thought_excerpt)`.
#[must_use]
pub fn strip_think_blocks(input: &str) -> (String, Option<String>) {
    let mut visible = String::with_capacity(input.len());
    let mut thoughts = Vec::new();
    let mut rest = input;
    while let Some(start) = rest.find("<think>") {
        visible.push_str(&rest[..start]);
        let after_start = &rest[start + "<think>".len()..];
        if let Some(end) = after_start.find("</think>") {
            thoughts.push(after_start[..end].trim());
            rest = &after_start[end + "</think>".len()..];
        } else {
            thoughts.push(after_start.trim());
            rest = "";
            break;
        }
    }
    visible.push_str(rest);
    let excerpt = if thoughts.is_empty() {
        None
    } else {
        Some(thoughts.join(" "))
    };
    (visible, excerpt)
}

/// Extracts the first JSON tool call object from a CLI response line.
#[must_use]
pub fn extract_tool_call(text: &str) -> Option<RawToolCall> {
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    if end < start {
        return None;
    }
    let val: Value = serde_json::from_str(&text[start..=end]).ok()?;
    let name = val.get("name")?.as_str()?.to_owned();
    let args = val
        .get("args")
        .or_else(|| val.get("arguments"))
        .cloned()
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
    Some(RawToolCall {
        call_id: None,
        name,
        arguments: args,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consent_prompt_and_think_stripping_work() {
        assert!(is_consent_prompt(b"Run shell? Allow? [y/N]: "));
        assert!(!is_consent_prompt(b"{\"name\":\"read_robot\",\"args\":{\"x\":1}}\n"));
        let (clean, thought) = strip_think_blocks("<think>probe 2</think>{\"name\":\"read_robot\",\"args\":{\"x\":2}}");
        assert_eq!(thought.as_deref(), Some("probe 2"));
        let call = extract_tool_call(&clean);
        assert!(call.is_some_and(|c| c.name == "read_robot"));
    }
}
