//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-bridge/src/drivers_http.rs
//! - @math:      (none)
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Zero-tokio sync HTTPS drivers (`GeminiDriver`, `OpenAiCompatDriver`, `AnthropicDriver`) using `ureq` with header-only auth, `thoughtSignature` preservation, token accounting, and bounded 429/503 retries.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      Request/response formatting, lossless multi-turn history, secret-redacted errors, and retry backoff.
//!    - Excludes:  Any oracle fields, API-key logging, or `?key=` URL query strings.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Send Gemini keys strictly via `x-goog-api-key` header; preserve response `parts` (including `thoughtSignature`); set `parallel_tool_calls: false` (OpenAI) and `disable_parallel_tool_use: true` (Anthropic, unless thinking is enabled).
//!    - Never:     Embed credentials in URLs, trace files, or error messages.
//! 4. VERIFICATION:
//!    - Tests:     Unit tests verifying Gemini URL cleanliness, `thoughtSignature` round-trip, OpenAI/Anthropic payload parsing, and key redaction (zero live network required in CI).

use std::time::{Duration, Instant};

use noesis_trace::LlmObservation;
use serde_json::{Value, json};

use crate::LlmDriver;
use crate::types::{
    DriverError, DriverTurn, RawToolCall, anthropic_tools_schema, gemini_tools_schema,
    openai_tools_schema, redact_secret,
};

const MAX_RETRIES: u32 = 3;
const HTTP_TIMEOUT_SECS: u64 = 60;

fn http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS))
        .build()
}

fn post_json_with_retry(
    url: &str,
    headers: &[(&str, &str)],
    body: &Value,
    secret: &str,
) -> Result<(Value, u64), DriverError> {
    let agent = http_agent();
    let payload = body.to_string();
    let start = Instant::now();

    for attempt in 0..=MAX_RETRIES {
        let mut req = agent.post(url).set("Content-Type", "application/json");
        for &(k, v) in headers {
            req = req.set(k, v);
        }
        match req.send_string(&payload) {
            Ok(resp) => {
                let text = resp
                    .into_string()
                    .map_err(|e| DriverError::Protocol(redact_secret(&e.to_string(), secret)))?;
                let json_val: Value = serde_json::from_str(&text)
                    .map_err(|e| DriverError::Protocol(redact_secret(&e.to_string(), secret)))?;
                return Ok((json_val, start.elapsed().as_millis() as u64));
            }
            Err(ureq::Error::Status(status, resp)) => {
                let retryable = status == 429 || status == 503;
                let err_body = resp.into_string().unwrap_or_default();
                if retryable && attempt < MAX_RETRIES {
                    std::thread::sleep(Duration::from_millis(500 * (1u64 << attempt)));
                    continue;
                }
                return Err(DriverError::Http {
                    status,
                    message: redact_secret(&truncate_err(&err_body), secret),
                });
            }
            Err(ureq::Error::Transport(t)) => {
                if attempt < MAX_RETRIES {
                    std::thread::sleep(Duration::from_millis(500 * (1u64 << attempt)));
                    continue;
                }
                return Err(DriverError::Http {
                    status: 0,
                    message: redact_secret(&t.to_string(), secret),
                });
            }
        }
    }
    Err(DriverError::Http {
        status: 0,
        message: "retry budget exhausted".to_owned(),
    })
}

fn truncate_err(s: &str) -> String {
    s.chars().take(240).collect()
}

/// Native Google Gemini HTTPS driver (`x-goog-api-key` header only; preserves `thoughtSignature`).
pub struct GeminiDriver {
    api_key: String,
    model: String,
    base_url: String,
    system_prompt: String,
    contents: Vec<Value>,
    pending_call_names: Vec<String>,
}

impl GeminiDriver {
    /// Creates a Gemini driver from explicit credentials and model name.
    #[must_use]
    pub fn new(api_key: String, model: String) -> Self {
        Self {
            api_key,
            model,
            base_url: "https://generativelanguage.googleapis.com".to_owned(),
            system_prompt: crate::SYSTEM_PROMPT.to_owned(),
            contents: Vec::new(),
            pending_call_names: Vec::new(),
        }
    }

    /// Creates a Gemini driver reading `GEMINI_API_KEY` from the environment.
    pub fn from_env(model: Option<String>) -> Result<Self, DriverError> {
        let key = std::env::var("GEMINI_API_KEY")
            .ok()
            .filter(|s| !s.is_empty())
            .ok_or(DriverError::MissingEnv("GEMINI_API_KEY"))?;
        Ok(Self::new(
            key,
            model.unwrap_or_else(|| "gemini-2.5-flash".to_owned()),
        ))
    }

    /// Endpoint URL guaranteed free of `?key=` credentials.
    #[must_use]
    pub fn endpoint_url(&self) -> String {
        format!(
            "{}/v1beta/models/{}:generateContent",
            self.base_url.trim_end_matches('/'),
            self.model
        )
    }

    fn build_request_body(&self) -> Value {
        json!({
            "systemInstruction": {
                "parts": [{ "text": self.system_prompt }]
            },
            "tools": gemini_tools_schema(),
            "contents": self.contents,
        })
    }

    fn parse_response(&mut self, resp: &Value) -> Result<DriverTurn, DriverError> {
        let candidate_content = resp
            .pointer("/candidates/0/content")
            .ok_or_else(|| DriverError::Protocol("missing candidates[0].content".to_owned()))?;
        // Preserve response parts (including thoughtSignature) losslessly.
        self.contents.push(candidate_content.clone());

        let mut calls = Vec::new();
        let mut thoughts = Vec::new();
        self.pending_call_names.clear();

        if let Some(parts) = candidate_content.get("parts").and_then(Value::as_array) {
            for part in parts {
                if part.get("thought").and_then(Value::as_bool) == Some(true)
                    && let Some(t) = part.get("text").and_then(Value::as_str)
                {
                    thoughts.push(t);
                }
                if let Some(fc) = part.get("functionCall")
                    && let Some(name) = fc.get("name").and_then(Value::as_str)
                {
                    let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                    self.pending_call_names.push(name.to_owned());
                    calls.push(RawToolCall {
                        call_id: None,
                        name: name.to_owned(),
                        arguments: args,
                    });
                }
            }
        }

        let tokens_used = resp
            .pointer("/usageMetadata/totalTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let thinking_tokens = resp
            .pointer("/usageMetadata/thoughtsTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let thought_excerpt = if thoughts.is_empty() {
            None
        } else {
            Some(thoughts.join(" "))
        };

        Ok(DriverTurn {
            calls,
            latency_ms: 0,
            tokens_used,
            thinking_tokens,
            thought_excerpt,
        })
    }
}

impl LlmDriver for GeminiDriver {
    fn provider_name(&self) -> &str {
        "gemini"
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn reset(&mut self, system_prompt: &str) {
        self.system_prompt = system_prompt.to_owned();
        self.contents.clear();
        self.pending_call_names.clear();
    }

    fn next_turn(&mut self, observations: &[LlmObservation]) -> Result<DriverTurn, DriverError> {
        if self.pending_call_names.is_empty() {
            let text = observations
                .last()
                .map(|o| o.to_agent_json().to_string())
                .unwrap_or_else(|| LlmObservation::kickoff().to_agent_json().to_string());
            self.contents.push(json!({
                "role": "user",
                "parts": [{ "text": text }]
            }));
        } else {
            let mut parts = Vec::new();
            for (idx, name) in self.pending_call_names.iter().enumerate() {
                let payload = observations
                    .get(idx)
                    .or_else(|| observations.last())
                    .map(LlmObservation::to_agent_json)
                    .unwrap_or_else(|| json!({}));
                parts.push(json!({
                    "functionResponse": {
                        "name": name,
                        "response": payload
                    }
                }));
            }
            self.contents.push(json!({
                "role": "user",
                "parts": parts
            }));
            self.pending_call_names.clear();
        }

        let url = self.endpoint_url();
        let body = self.build_request_body();
        let (resp, latency_ms) =
            post_json_with_retry(&url, &[("x-goog-api-key", &self.api_key)], &body, &self.api_key)?;
        let mut turn = self.parse_response(&resp)?;
        turn.latency_ms = latency_ms;
        Ok(turn)
    }
}

/// OpenAI-compatible chat-completions driver (Ollama, LM Studio, `llama.cpp`, vLLM, OpenRouter, OpenAI, DeepSeek).
pub struct OpenAiCompatDriver {
    base_url: String,
    api_key: String,
    model: String,
    messages: Vec<Value>,
    pending_call_ids: Vec<String>,
}

impl OpenAiCompatDriver {
    /// Creates an OpenAI-compatible driver targeting `base_url` (e.g., `http://127.0.0.1:11434/v1`).
    #[must_use]
    pub fn new(base_url: String, api_key: String, model: String) -> Self {
        Self {
            base_url,
            api_key,
            model,
            messages: Vec::new(),
            pending_call_ids: Vec::new(),
        }
    }

    /// Reads `NOESIS_OPENAI_BASE_URL` and optional `OPENAI_API_KEY` from environment.
    pub fn from_env(base_url: Option<String>, model: Option<String>) -> Result<Self, DriverError> {
        let url = base_url
            .or_else(|| std::env::var("NOESIS_OPENAI_BASE_URL").ok())
            .unwrap_or_else(|| "http://127.0.0.1:11434/v1".to_owned());
        let key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
        let mdl = model.unwrap_or_else(|| "llama3.2".to_owned());
        Ok(Self::new(url, key, mdl))
    }

    fn build_request_body(&self) -> Value {
        json!({
            "model": self.model,
            "messages": self.messages,
            "tools": openai_tools_schema(),
            "parallel_tool_calls": false,
        })
    }

    fn parse_response(&mut self, resp: &Value) -> Result<DriverTurn, DriverError> {
        let msg = resp
            .pointer("/choices/0/message")
            .ok_or_else(|| DriverError::Protocol("missing choices[0].message".to_owned()))?;
        self.messages.push(msg.clone());
        self.pending_call_ids.clear();

        let mut calls = Vec::new();
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let id = tc.get("id").and_then(Value::as_str).unwrap_or("call_0").to_owned();
                let name = tc
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let raw_args = tc
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("{}");
                let args: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
                self.pending_call_ids.push(id.clone());
                calls.push(RawToolCall {
                    call_id: Some(id),
                    name,
                    arguments: args,
                });
            }
        }

        let tokens_used = resp
            .pointer("/usage/total_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let thinking_tokens = resp
            .pointer("/usage/completion_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let thought_excerpt = msg
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);

        Ok(DriverTurn {
            calls,
            latency_ms: 0,
            tokens_used,
            thinking_tokens,
            thought_excerpt,
        })
    }
}

impl LlmDriver for OpenAiCompatDriver {
    fn provider_name(&self) -> &str {
        "openai-compat"
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn reset(&mut self, system_prompt: &str) {
        self.messages.clear();
        self.messages.push(json!({ "role": "system", "content": system_prompt }));
        self.pending_call_ids.clear();
    }

    fn next_turn(&mut self, observations: &[LlmObservation]) -> Result<DriverTurn, DriverError> {
        if self.pending_call_ids.is_empty() {
            let text = observations
                .last()
                .map(|o| o.to_agent_json().to_string())
                .unwrap_or_else(|| LlmObservation::kickoff().to_agent_json().to_string());
            self.messages.push(json!({ "role": "user", "content": text }));
        } else {
            for (idx, id) in self.pending_call_ids.iter().enumerate() {
                let text = observations
                    .get(idx)
                    .or_else(|| observations.last())
                    .map(|o| o.to_agent_json().to_string())
                    .unwrap_or_else(|| "{}".to_owned());
                self.messages.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": text,
                }));
            }
            self.pending_call_ids.clear();
        }

        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let body = self.build_request_body();
        let auth = if self.api_key.is_empty() {
            String::new()
        } else {
            format!("Bearer {}", self.api_key)
        };
        let headers: Vec<(&str, &str)> = if auth.is_empty() {
            Vec::new()
        } else {
            vec![("Authorization", auth.as_str())]
        };
        let (resp, latency_ms) = post_json_with_retry(&url, &headers, &body, &self.api_key)?;
        let mut turn = self.parse_response(&resp)?;
        turn.latency_ms = latency_ms;
        Ok(turn)
    }
}

/// Native Anthropic Messages API driver (`x-api-key`, `anthropic-version: 2023-06-01`).
pub struct AnthropicDriver {
    api_key: String,
    model: String,
    thinking_enabled: bool,
    system_prompt: String,
    messages: Vec<Value>,
    pending_tool_use_ids: Vec<String>,
}

impl AnthropicDriver {
    /// Creates an Anthropic driver with explicit credentials and optional thinking flag.
    #[must_use]
    pub fn new(api_key: String, model: String, thinking_enabled: bool) -> Self {
        Self {
            api_key,
            model,
            thinking_enabled,
            system_prompt: crate::SYSTEM_PROMPT.to_owned(),
            messages: Vec::new(),
            pending_tool_use_ids: Vec::new(),
        }
    }

    /// Reads `ANTHROPIC_API_KEY` from the environment.
    pub fn from_env(model: Option<String>) -> Result<Self, DriverError> {
        let key = std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .filter(|s| !s.is_empty())
            .ok_or(DriverError::MissingEnv("ANTHROPIC_API_KEY"))?;
        Ok(Self::new(
            key,
            model.unwrap_or_else(|| "claude-sonnet-4-20250514".to_owned()),
            false,
        ))
    }

    fn build_request_body(&self) -> Value {
        let tool_choice = if self.thinking_enabled {
            json!({ "type": "auto" })
        } else {
            json!({ "type": "auto", "disable_parallel_tool_use": true })
        };
        json!({
            "model": self.model,
            "max_tokens": 1024,
            "system": self.system_prompt,
            "tools": anthropic_tools_schema(),
            "tool_choice": tool_choice,
            "messages": self.messages,
        })
    }

    fn parse_response(&mut self, resp: &Value) -> Result<DriverTurn, DriverError> {
        let content = resp
            .get("content")
            .and_then(Value::as_array)
            .ok_or_else(|| DriverError::Protocol("missing content array".to_owned()))?;
        self.messages.push(json!({ "role": "assistant", "content": content }));
        self.pending_tool_use_ids.clear();

        let mut calls = Vec::new();
        let mut thoughts = Vec::new();
        for block in content {
            match block.get("type").and_then(Value::as_str) {
                Some("tool_use") => {
                    let id = block.get("id").and_then(Value::as_str).unwrap_or("tu_0").to_owned();
                    let name = block.get("name").and_then(Value::as_str).unwrap_or("").to_owned();
                    let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                    self.pending_tool_use_ids.push(id.clone());
                    calls.push(RawToolCall {
                        call_id: Some(id),
                        name,
                        arguments: input,
                    });
                }
                Some("thinking") => {
                    if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                        thoughts.push(t);
                    }
                }
                _ => {}
            }
        }

        let input_tokens = resp
            .pointer("/usage/input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let output_tokens = resp
            .pointer("/usage/output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let thought_excerpt = if thoughts.is_empty() {
            None
        } else {
            Some(thoughts.join(" "))
        };

        Ok(DriverTurn {
            calls,
            latency_ms: 0,
            tokens_used: input_tokens.saturating_add(output_tokens),
            thinking_tokens: 0,
            thought_excerpt,
        })
    }
}

impl LlmDriver for AnthropicDriver {
    fn provider_name(&self) -> &str {
        "anthropic"
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn reset(&mut self, system_prompt: &str) {
        self.system_prompt = system_prompt.to_owned();
        self.messages.clear();
        self.pending_tool_use_ids.clear();
    }

    fn next_turn(&mut self, observations: &[LlmObservation]) -> Result<DriverTurn, DriverError> {
        if self.pending_tool_use_ids.is_empty() {
            let text = observations
                .last()
                .map(|o| o.to_agent_json().to_string())
                .unwrap_or_else(|| LlmObservation::kickoff().to_agent_json().to_string());
            self.messages.push(json!({ "role": "user", "content": text }));
        } else {
            let mut blocks = Vec::new();
            for (idx, id) in self.pending_tool_use_ids.iter().enumerate() {
                let text = observations
                    .get(idx)
                    .or_else(|| observations.last())
                    .map(|o| o.to_agent_json().to_string())
                    .unwrap_or_else(|| "{}".to_owned());
                blocks.push(json!({
                    "type": "tool_result",
                    "tool_use_id": id,
                    "content": text,
                }));
            }
            self.messages.push(json!({ "role": "user", "content": blocks }));
            self.pending_tool_use_ids.clear();
        }

        let body = self.build_request_body();
        let (resp, latency_ms) = post_json_with_retry(
            "https://api.anthropic.com/v1/messages",
            &[
                ("x-api-key", &self.api_key),
                ("anthropic-version", "2023-06-01"),
            ],
            &body,
            &self.api_key,
        )?;
        let mut turn = self.parse_response(&resp)?;
        turn.latency_ms = latency_ms;
        Ok(turn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemini_url_never_contains_api_key_and_preserves_thought_signature() -> Result<(), DriverError> {
        let mut drv = GeminiDriver::new("secret-gem-key".to_owned(), "gemini-2.5-flash".to_owned());
        assert!(!drv.endpoint_url().contains("?key="));
        assert!(!drv.endpoint_url().contains("secret-gem-key"));

        let fake_resp = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "thought": true, "text": "testing robot 2" },
                        {
                            "functionCall": { "name": "read_robot", "args": { "x": 2 } },
                            "thoughtSignature": "SIG_OPAQUE_ABC123"
                        }
                    ]
                }
            }],
            "usageMetadata": { "totalTokenCount": 42, "thoughtsTokenCount": 11 }
        });
        let turn = drv.parse_response(&fake_resp)?;
        assert_eq!(turn.calls.len(), 1);
        assert_eq!(turn.tokens_used, 42);
        assert_eq!(turn.thinking_tokens, 11);
        assert_eq!(turn.thought_excerpt.as_deref(), Some("testing robot 2"));
        let stored = serde_json::to_string(&drv.contents).unwrap_or_default();
        assert!(stored.contains("SIG_OPAQUE_ABC123"));
        Ok(())
    }

    #[test]
    fn openai_and_anthropic_parse_and_disable_parallel_calls() -> Result<(), DriverError> {
        let mut oa = OpenAiCompatDriver::new("http://127.0.0.1:11434/v1".to_owned(), String::new(), "m".to_owned());
        assert_eq!(oa.build_request_body()["parallel_tool_calls"], false);
        let oa_resp = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "function": { "name": "move_robot", "arguments": "{\"x\":3,\"dir\":\"d\"}" }
                    }]
                }
            }],
            "usage": { "total_tokens": 17 }
        });
        let oa_turn = oa.parse_response(&oa_resp)?;
        assert_eq!(oa_turn.calls.len(), 1);
        assert_eq!(oa_turn.tokens_used, 17);

        let mut ant = AnthropicDriver::new("sk-ant-secret".to_owned(), "claude".to_owned(), false);
        assert_eq!(ant.build_request_body()["tool_choice"]["disable_parallel_tool_use"], true);
        let ant_resp = json!({
            "content": [{ "type": "tool_use", "id": "tu_9", "name": "read_robot", "input": { "x": 4 } }],
            "usage": { "input_tokens": 10, "output_tokens": 5 }
        });
        let ant_turn = ant.parse_response(&ant_resp)?;
        assert_eq!(ant_turn.calls.len(), 1);
        assert_eq!(ant_turn.tokens_used, 15);
        Ok(())
    }
}
