# Noesis Stage-0 — Public Reproducibility Package (`v1.0`)

> **Release Status:** `v1.0 — READY FOR PUBLIC RELEASE`  
> **Paper:** [paper/stage0-mcp-frame-hijacking-v1.0.md](./paper/stage0-mcp-frame-hijacking-v1.0.md)

Standalone, headless Rust `2024` reproducibility package for **Active Controllability Tracking and Contextual Frame Hijacking in Tool-Using LLMs: Evidence from a Sealed MCP Micro-Arena**.

---

## Contents

- **`paper/stage0-mcp-frame-hijacking-v1.0.md`** — Preprint-ready `v1.0` paper (`Abstract`, `6` experimental waves, `94` episodes, `3`-model worst-case ladder, formal invariants, related work, and conclusions).
- **`crates/noesis-arena`** — Deterministic `10×10` grid physics, checkerboard floor parity, symmetric solid-block collision, and compile-time `mod oracle_seal` + linear `OracleKey` zero-leak boundary (`0` hot-path heap allocations).
- **`crates/noesis-trace`** — Append-only JSONL trace logger separating `sealed_oracle` from `llm_observation` via `GodViewKey`.
- **`crates/noesis-bridge`** — Model-agnostic `LlmDriver` trait, `mcp_stdio` JSON-RPC 2.0 server, `ScriptedBayesianDriver` (`25`-line pure-math baseline), and `RandomDriver` (`20.2%` uniform floor).
- **`crates/noesis-cli`** — Headless benchmark runner and release performance harness.
- **`results/`** — All `4` aggregated JSON receipt archives:
  - `stage0_scarcity_benchmark.json` (Waves 1–4 + `1,000`-episode baselines + exact 2-sided paired sign-flip tests)
  - `stage0_mcp_distractor_pilot.json` (Wave 5: `sig_x7k2` Pure Nonce vs. Alien Neutral Trivia vs. In-Domain Negative IT Disasters)
  - `stage0_pro_worstcase_probe.json` (Wave 6: `Gemini Helium (XHigh)` worst-case probe)
  - `stage0_neon_worstcase_probe.json` (Wave 6: `Gemini Neon (Medium)` worst-case probe)

---

## Quick Verification

```bash
cargo test --workspace --lib --bins
cargo test -p noesis-arena --doc
cargo test -p noesis-trace --doc
```

*(Note: `noesis-trace` includes a `compile_fail` doc-test proving `replay` is compiled out when `replay-reader` is disabled, so run `-p noesis-trace --doc` standalone rather than under `--workspace` feature unification.)*
