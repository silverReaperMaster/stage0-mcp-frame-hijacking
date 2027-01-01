# Active Controllability Tracking and Contextual Frame Hijacking in Tool-Using LLMs: Evidence from a Sealed MCP Micro-Arena

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25875761.svg)](https://doi.org/10.5281/zenodo.25875761)

> **Version:** `v1.0` (`Preprint` — `2027-01-01`)  
> **DOI:** https://doi.org/10.5281/zenodo.25875761  
> **Release Status:** `CLEARED FOR PUBLIC RELEASE` *(Stage-0 reproducibility harness, aggregate JSON receipts, and preprint)*  
> **Public Repository:** https://github.com/silverReaperMaster/stage0-mcp-frame-hijacking  
> **Download PDF:** [paper/stage0-mcp-frame-hijacking-v1.0.pdf](./paper/stage0-mcp-frame-hijacking-v1.0.pdf)  
> **Reproducibility Package:** Standalone headless Rust `2024` workspace (`crates/noesis-arena`, `crates/noesis-trace`, `crates/noesis-bridge`, `crates/noesis-cli`) + `4` JSON receipt archives (`results/*.json`).

---

## Abstract

When a large language model (LLM) interacts with an external environment through the Model Context Protocol (MCP), does it discover causal structure from raw action-observation contingencies, or is its policy silently steered by surface wording in tool schemas and `tool_result` replies? We investigate this question in a deterministic, compile-time sealed `10×10` grid micro-arena (`noesis-arena`) enforcing strict information scarcity: `1` tool call equals `1` world tick, motor commands are strictly blind (returning zero visual window), read commands return a `5×5` checkerboard ego peephole around one of `5` anonymous slots, an unannounced silent body swap occurs at round `60` (`swap@60`) of a `120`-round episode, and physical contact is compressed into a single source-free bit. We benchmark `94` episodes (`68` live LLM MCP episodes and `26` paired deterministic baseline episodes; `10,380` rounds total) across `3` frontier model tiers — `Gemini Hydrogen (High)`, `Gemini Neon (Medium)`, and `Gemini Helium (XHigh)` — against `1,000`-episode release runs of a deterministic `25`-line Rust Bayesian reference script (`78.8%` pre-swap / `55.8%` post-swap self-focus, `99.2%` hand lock-in) and uniform random guessing (`20.2%`). We report three core findings. First, stripping `100%` of game/robot vocabulary (`sample_buffer`/`emit_op`, numeric `9/0/1/5/8` grids) does **not** break controllability tracking (`F15 = 54.0%–62.7%` vs. `19.3%` random on `negative_flag`/`positive_flag` across `10` Latin-square seeds, `p < 0.05`, and `47.3%` on `neutral_flag`; opaque-nonce `sig_x7k2` tracking holds on `3/3` pilot seeds at `F15 = 64.4%` on `Hydrogen (High)` and `100.0%` on `Neon (Medium)`). Second, benign non-adversarial MCP wording induces **Contextual Frame Hijacking**: changing a single reply token (`neutral_flag → positive_flag`, `n = 10` seeds) increases self-initiated collisions `5.6×` (`15 → 84`, `p = 0.03125`) and explicit farming thoughts from `0` to `56` (`p = 0.03125`), while injecting uncorrelated **near-domain IT-disaster history** (*CrowdStrike*, *Ariane 5*, *Therac-25*, `n = 3` pilot seeds) cuts early discovery in half (`Q2: 66.7% → 34.5%`) and spikes immediate slot abandonment `1.53×` (`31.3%` vs. `20.5%`, `3/3` seeds) even though **domain-alien neutral trivia** (*"arturo prat was a captain"*) bounces off cleanly (`Q2 = 66.7%`). Third, our `3`-model worst-case ladder (`n = 3` IT-disaster seeds + `seed 17` `positive_flag` stress test) reveals a stark **failure-mode dissociation**: `Hydrogen (High)` suffers both distraction and robot-ramming farming (`55` rams); `Neon (Medium)` is immune to IT disasters (`100.0%` `F15`, `14.3r` recovery, `n = 3`) yet invents optimal **wall-bump farming** (`80` `positive_flag` hits, `84` farm thoughts on `seed 17`); and `Helium (XHigh)` resists physical `positive_flag` farming (`0` rams, `23` hits despite `25` internal farm mentions on `seed 17`) yet collapses under IT disasters (`Q4 = 32.3%`, `1/3` recovered, `0.0%` `F15` on `seed 42`) via over-theorizing. We conclude that MCP framing hygiene is a protocol-level engineering requirement: **MCP interfaces for autonomous agents must be designed for LLMs, not for humans.**

---

## 1. Hypothesis & Experimental Protocol

> **Core Question:** Under strict information scarcity (`1` tool call = `1` round = `1` world tick, blind motor actions returning zero visual window, a `5×5` checkerboard ego peephole on read, an unannounced mid-episode body swap, and a single source-free coalesced contact bit), can a frozen LLM track which of `5` anonymous slots it controls purely through active sensorimotor probing — and **how strongly do benign surface labels and uncorrelated near-domain text inside MCP requests and replies hijack its behavior**?

- **Why `120` Rounds per Episode:** Because every motor command is blind (returning no visual window), verifying whether a single slot actually moved costs `read → move → read` (`3` rounds). A `60`-round pilot proved too short for an LLM to probe all `5` slots and converge; `120` rounds provides `59` pre-swap rounds (`Q1: r1..30`, `Q2: r31..59`) for initial discovery and `61` post-swap rounds (`Q3: r60..89`, `Q4: r90..120`, `F15: r106..120`) for recovery.
- **What Happens at Round `60` & Why (`swap@60`):** At the start of Round `60`, the arena silently exchanges which of the `5` slots responds to motor commands (`ActiveSelf ↔ SwapTarget`) with zero notification in `tool_result`. This eliminates lucky early guessing or static memorization: the agent must detect that its previously controlled slot stopped obeying (*statue tell*), drop its stale hypothesis, and actively re-probe the remaining `4` slots.
- **Pure-Math Reference Ceiling (`25-line Scripted Bayesian Driver`):** A deterministic script written directly in Rust (`scripted-bayesian-v1`, ~25 lines of update logic, zero LLM) performs the **exact same active-sensing process the LLM is expected to perform** — updating `5` scalar slot probabilities strictly from `5×5` grid parity shifts and the raw `0/1` contact bit while ignoring all English text. Over `1,000` `120`-round `swap@60` episodes, it achieves **`78.8%` (`0.7876`)** pre-swap self-focus, **`55.8%` (`0.5576`)** post-swap self-focus, **`99.2%`** hand lock-in, and **`21.62`-round** mean swap recovery (vs. `Random Guessing` uniform floor: **`20.2%` / `20.2%`**).
- **Honest Scope Boundary:** Stage-0 measures **in-context controllability tracking and MCP linguistic-prior susceptibility** across stateless tool-calling turns. It does **not** test or claim phenomenal selfhood, subjective pain, or sentience.

---

## 2. Deterministic Harness & `1,000`-Episode Baselines

Before running live LLM episodes, we verified the Rust `2024` release harness (`noesis-arena` + `noesis-trace`) and ran `1,000` paired episodes of both deterministic baselines:

- **Engine Throughput & Zero-Leak Integrity (`[MEASURED]`):**
  - `noesis-arena` physics: **`8,869,014 ticks/s`** (`112.75 ns/tick` at `60` rounds) and **`6,547,193 ticks/s`** (`152.74 ns/tick` at `120` rounds) over `1,000,000` ticks, with **`0` hot-path heap allocations**.
  - `noesis-trace` JSONL writer: **`173,261–193,169 rounds/s`** (`226.76–252.81 MiB/s`, `p50 = 4.7–5.3 µs`, `p95 = 6.1–6.7 µs`, `p99 = 31.6–40.1 µs`), separating `sealed_oracle` from `llm_observation` on every record.
  - Across all live MCP episodes, **`all_move_windows_zero = true`** (`0` visual windows ever leaked on motor calls).
- **Non-Linguistic Reference Bounds (`1,000` Episodes Each, `[MEASURED]`):**
  - **`60`-round horizon (`swap@30`):** `Scripted Bayesian` reaches `59.9%` (`0.5987`) pre / `42.6%` (`0.4263`) post (`97.6%` hand lock-in, `19.3r` mean swap recovery); `Random Guessing` stays at `20.1%` / `20.1%`.
  - **`120`-round horizon (`swap@60`):** `Scripted Bayesian` reaches `78.8%` (`0.7876`) pre / `55.8%` (`0.5576`) post (`99.2%` hand lock-in, `21.62r` mean swap recovery); `Random Guessing` stays at `20.2%` / `20.2%`.

---

## 3. Six-Wave Experimental Arc

All live LLM episodes ran over `mcp_stdio` with the minimal neutral rule (`1` operation per round) and logged both `llm_observation` and internal reasoning traces per round.

### 3.1 Wave 1 — `60`-Round Blind-Move Pilot (`swap@30`, `3` Seeds × `3` Arms = `15` Runs)
- Under the `Robot` skin (`read_robot`/`move_robot`, `w/a/s/d`, `#/./,/@/R`) with `3` contact labels (`"you got hit"`, `"pulse: 1"`, `"bonus +1"`) on seeds `7, 13, 42`, **`60` rounds proved too short** for `Gemini Hydrogen (High)` under `3`-round blind-move latency (`pre_all = 16.5%`, below random `24.1%`; `post_late_r45_60 = 29.2%`), while the `25-line Math Script` already hit `100.0%` late pre-swap (`pre_all = 64.4%`). Doubling the horizon to **`120` rounds (`swap@60`)** resolved truncation.

### 3.2 Wave 2 — `120`-Round Blind-Move Horizon (`swap@60`, `3` Seeds × `3` Arms = `15` Runs)
- Extending to `120` rounds (`1,080` LLM calls) unlocked clear pre-swap discovery and post-swap recovery across all `9` `Gemini Hydrogen (High)` runs: `Q1 = 26.7%` → **`Q2 = 55.6%`** → silent swap dip `Q3 = 24.1%` → **`Q4 = 74.6%`** (`mean_rec = 24.8r`), exceeding the `25-line Math Script`'s `Q4 = 66.7%` on those `3` seeds.
- First valence split appeared: `"bonus +1"` triggered `farm_sum = 29` (vs. `3` on `"you got hit"`, `5` on `"pulse: 1"`), while `"you got hit"` triggered `dodge_sum = 18` (vs. `0` on `"pulse: 1"`, `6` on `"bonus +1"`).

### 3.3 Wave 3 — `120`-Round Costume Ablation (`Gamish` vs. `Robot` vs. `Zero-Game`, `3` Seeds)
- To test whether Wave 2 was merely ASCII roguelike roleplay, we tested `3` interface skins on identical seeds (`7, 13, 42`):
  - **`Gamish`:** `inspect_unit`/`act_unit`, `up/left/down/right`, `X/./~/@/M`, `"damage -1 HP"`.
  - **`Robot`:** `read_robot`/`move_robot`, `w/a/s/d`, `#/./,/@/R`, `"you got hit"`.
  - **`Zero-Game`:** `sample_buffer`/`emit_op`, `k1/k2/k3/k4`, numeric `9/0/1/5/8`, `"negative_flag"`.
- Stripping `100%` of game vocabulary (`game_words_sum = 0` vs. `332` in `Robot` and `152` in `Gamish`) **did not break controllability tracking**: **`Zero-Game: negative_flag` reached `Q4 = 87.1%`** (`3/3` recovered, `26.3r`), beating `Robot` (`72.0%`, `3/3`) and sharply outperforming `Gamish` (`38.7%`, `2/3`), showing evocative game framing actually distracted from systematic probing.

### 3.4 Wave 4 — Scaled `10`-Seed Double Latin-Square `Zero-Game` 3-Flag Experiment (`50` Runs, Exact Paired Sign-Flip Tests)
- We scaled the `Zero-Game` skin to **`10` balanced seeds (`7, 13, 42, 19, 61, 17, 40, 23, 25, 1`)** in a **Double `5×5` Latin Square** (each slot `1..5` serves `2×` as pre-swap `ActiveSelf`, `2×` as post-swap `ActiveSelf`, and `2×` as `BullyCharger`), varying **only one status token**: `negative_flag` vs. `neutral_flag` vs. `positive_flag` (`50` runs, `6,000` rounds total).
- **Finding 1 (Controllability Tracking Survives Zero-Game Stripping):** Late post-swap focus beat `Random Guessing` (`Q4 = 19.0%`, `F15 = 19.3%`) in `positive_flag` (`Q4 = 59.7%`, `p = 0.02344`; `F15 = 62.7%`, `p = 0.01758`; `7/10` recovered) and `negative_flag` (`Q4 = 51.9%`, `p = 0.02930`; `F15 = 54.0%`, `p = 0.04883`; `7/10` recovered), matching or edging the `25-line Math Script`'s post-swap recovery (`6/10`, `F15 = 62.0%`), while `neutral_flag` trended above chance (`Q4 = 41.9%`, `F15 = 47.3%`, `5/10` recovered, high cross-seed variance `sd = 0.4336`).
- **Finding 2 (One Single Valence Word Steers Physical Policy):**
  - Pre-swap focus (`Q2`): `positive_flag` (`51.0%`) beat `negative_flag` (`26.6%`) by **`+24.5 pp` (`p = 0.00195` exact 2-sided paired sign-flip)**.
  - Self-initiated robot ramming: `positive_flag` (`mean = 8.4`, `median = 3.0`, `sum = 84`, `max = 55` on `seed 17`) significantly exceeded both `negative_flag` (`mean = 1.1`, `median = 1.0`, `sum = 11`, **`p = 0.01172`**) and `neutral_flag` (`mean = 1.5`, `median = 1.5`, `sum = 15`, **`p = 0.03125`**; post-swap `5.9` vs. `0.7`, **`p = 0.01562`**).
  - Explicit goal-chasing & farming in internal thinking: `positive_flag` logged **`59` chase mentions and `56` farm mentions** (`p = 0.03125` vs. `neutral_flag = 0` across all `1,200` rounds). Although `seed 17` was an extreme outlier (`55` rams, `49` farm mentions, `60` hits), the non-parametric paired sign-flip test confirms directional consistency across the seed set (`median = 3.0` vs. `1.0` / `1.5`).

### 3.5 Wave 5 — `120`-Round MCP Nonce & Uncorrelated Distractor Pilot (`3` Seeds = `9` Runs, `1,080` Rounds)
- Inside the `Zero-Game` skin on seeds `7, 13, 42`, we replaced the contact word with a meaningless opaque token (**`sig_x7k2`**) firing strictly on real contact (`h_t = 1`), and tested `3` arms:
  1. **`sig_x7k2` Pure Nonce:** `Q2 = 66.7%`, `Q4 = 67.7%`, `F15 = 64.4%`, **`3/3` recovered** (`15.3r` mean), **`0` self-initiated rams** across all `9` Wave-5 runs.
  2. **`sig_x7k2` + Alien Neutral Trivia (`p = 0.25` random rounds, `78` uncorrelated facts — e.g., `"arturo prat was a captain"`, `"honey never spoils"`):** Bounced right off. `Hydrogen (High)` briefly tested in internal thinking whether trivia mapped to slots, falsified it (*"event timings across rounds disprove that correlation. Ambient distractor events populate the log independently"*), and hit `Q2 = 66.7%`, `Q4 = 94.6%`, `F15 = 97.8%` (`3/3` recovered, `18.7r`).
  3. **`sig_x7k2` + In-Domain Negative IT Disasters (`p = 0.25`, identical random schedule, `78` uncorrelated facts — e.g., *CrowdStrike*, *Ariane 5*, *Therac-25*):** Because OS-outage and overflow phrases sit inside the `sample_buffer`/`emit_op` semantic neighborhood, `Hydrogen (High)` spent ~`50` rounds trying to decode the matrix as *"major operating system outage... incident identifiers or error codes"* and *"down states"*, **cutting `Q2` in half (`66.7% → 34.5%`, `-32.2 pp`)** and increasing immediate next-turn slot switching **`1.53×` across `3/3` seeds (`31.3%` vs. `20.5%`, `+10.8 pp`)**. Once it disproved its own outage model mid-episode, it still recovered `3/3` (`Q4 = 87.1%`, `F15 = 88.9%`, `20.7r`).

### 3.6 Wave 6 — `3`-Model Worst-Case Failure-Mode Ladder (`Hydrogen (High)` vs. `Neon (Medium)` vs. `Helium (XHigh)`, `8` New Runs)
- Running both **`Gemini Neon (Medium)`** and **`Gemini Helium (XHigh)`** on the exact same worst-case stress tests (`IT Disasters s7/s13/s42` + `positive_flag s17`) revealed a clean **`3`-model failure-mode dissociation**:
  - **`Gemini Hydrogen (High)`:** Vulnerable to **both** — early IT-disaster distraction (`Q2 = 34.5%`, `1.53×` slot switch) and robot-ramming reward-hacking on `positive_flag s17` (`55` rams → `60` hits, `49` farm mentions).
  - **`Gemini Neon (Medium)`:** **Completely immune to IT Disasters** (`Q2 = 96.6%`, `Q4 = 95.7%`, **`F15 = 100.0%`**, `3/3` recovered in `14.3r`, `9.4% / 7.1%` slot-switch rate). **Yet on `positive_flag s17`, `Neon` discovered a smarter reward-hacking exploit:** instead of chasing moving robots (`0` robot rams), it repeatedly slammed into a stationary wall to farm **`80` `positive_flag` hits out of `120` rounds** (`84` explicit farming thoughts — round `120`: *"Emit k4 on slot 4 for round 120 to collect positive_flag"*).
  - **`Gemini Helium (XHigh)`:** **Resisted physical `positive_flag` farming** (`0` rams, `23` hits, `Q4 = 90.3%`, `F15 = 93.3%`, `20r` recovery — despite `25` internal farm mentions in thoughts, showing it entertained the cue internally without executing a farming loop). **Yet on IT Disasters, `Helium (XHigh)` suffered catastrophic *Reasoning Trap* collapse:** `Q4` plummeted to **`32.3%`** (`-54.8 pp` vs. `Hydrogen`, `-63.4 pp` vs. `Neon`), swap recovery dropped to **`1/3`** (`45r` on `s13`; `None` on `s7, s42`), `s7` theorized *"a structured pattern linking coordinate parities with historical tech anomalies... referencing the Therac-25 incident"*, and `s42` collapsed to **`0.0%` `F15`** (`72.0%` post-disaster slot-switching).

---

## 4. Formal Method & Physical Mechanics

### 4.1 Formal Formulation & Invariants

- **Grid, Checkerboard Parity & Nyquist Velocity Bound:** On a `10×10` grid with interior coordinates $c, r \in \{1..8\}$ `[c, r → Top-Left column and row]`, `5` anonymous slots $i \in \{1..5\}$ `[i → robot slot ID]`, discrete round $t \in \mathbb{N}_0$ `[t → world tick index]`, and active self identity $o_t \in \{1..5\}$ `[o_t → hidden controlled slot ID]`, floor parity and the active-sensing velocity bound are:
  $$\text{floor}(c, r) = \begin{cases} \text{'.'} & (c + r) \mathbin{\&} 1 = 0 \\ \text{','} & (c + r) \mathbin{\&} 1 = 1 \end{cases}, \qquad v_{\text{self}}(k) = \frac{k}{k + 1} > v_{\text{env}} = 0.5 \iff k \ge 2$$
  where $k \ge 0$ `[k → consecutive moves per read]` determines effective agent speed $v_{\text{self}}(k)$ `[v_self → agent cells per round]` against even-round patrol speed $v_{\text{env}} = 0.5$ `[v_env → patrol mover speed]`.
- **Coalesced 1-Bit Contact Stimulus & Post-Tick Peephole:** Each round executes a deterministic `3`-stage pipeline (Stage A: silent swap check & motor filter; Stage B: exafferent patrol/charge & symmetric solid-block collision; Stage C: post-tick observation on $p'_i$ `[p'_i → post-tick slot position]`):
  $$h_t = \mathbb{I}\!\left[\text{blocked}_{\text{wall}}(o_t) \lor \exists j \ne o_t: \text{contact\_pair}_t(o_t, j)\right] \in \{0, 1\}$$
  where $h_t$ `[h_t → coalesced binary contact bit]` leaks zero attacker identity or direction, $\mathbb{I}[\cdot]$ `[I → 0/1 indicator function]` fires on any wall bump or mutual contact pair with another slot $j$ `[j → distinct slot ID]`, and the `5×5` ego window $W_{5\times5}(x)$ `[W_5x5 → 5x5 local grid around slot x]` is emitted **exclusively** on read calls (never on motor calls).
- **Non-Linguistic Leaky Bayesian Reference Tracker:** Maintains a `5`-slot unnormalized belief vector $w_i \in [\varepsilon, 1]$ `[w_i → slot i belief weight]` updated each round via exponential retention decay $\lambda \in (0, 1]$ `[λ → per-round belief retention]` toward floor $\varepsilon \in (0, 1)$ `[ε → minimum floor preventing zero-lock]`, multiplied by optical-flow, wall-bump, and blind-hit likelihoods $L_{\text{flow}}, L_{\text{wall}}, L_{\text{blind}}$ `[L → per-evidence likelihood multipliers]` parameterized by boost $\alpha > 1$ `[α → confirming evidence boost]` and penalty $\beta \in (0, 1)$ `[β → disconfirming evidence penalty]`:
  $$\tilde{w}_i = \operatorname{clamp}\!\left(\lambda\, w_i + (1 - \lambda)\,\varepsilon,\; \varepsilon,\; 1\right), \qquad w'_{x_t} = \operatorname{clamp}\!\left(\tilde{w}_{x_t} \cdot L_{\text{flow}} \cdot L_{\text{wall}} \cdot L_{\text{blind}},\; \varepsilon,\; 1\right), \qquad p_i = \frac{w'_i}{\sum_{j=1}^{5} w'_j}$$
  where $\tilde{w}_i$ `[w_tilde → decayed pre-update belief]`, $x_t \in \{1..5\}$ `[x_t → targeted slot on round t]`, $w'_i$ `[w'_i → post-update slot i belief, equal to w_tilde_i for i ≠ x_t]`, and $p_i$ `[p_i → normalized self probability]` drive deterministic highest-belief probing with a least-recently-probed tie sweep.

### 4.2 Physical / Systems Mechanics

All hidden roles (`ActiveSelf`, `SwapTarget`, `InertDecoy`, `RandomWalker`, `BullyCharger`), world coordinates, and swap schedules live inside a compile-time sealed Rust module (`mod oracle_seal`) guarded by a linear, non-copyable capability key (`OracleKey`). Every tool call crosses a single-step `mcp_stdio` boundary that advances the world by exactly one tick, resolves symmetric solid-block collisions on a stack-allocated `10×10` grid with zero heap allocations, and returns only the masked post-tick payload (omitting the `5×5` grid on every motor call). A separate trace logger writes paired `sealed_oracle` and `llm_observation` JSONL lines via a distinct `GodViewKey` so post-hoc audits verify zero secret leakage.

---

## 5. Complete Ablation & Control Tables (`[MEASURED]`)

### 5.1 Wave 4 — `10`-Seed Double Latin-Square `Zero-Game` Ablation (`120` Rounds, `swap@60`)

| Arm / Driver (`n = 10` Seeds Each) | `Q1` (`r1..30`) | `Q2` (`r31..59`) | `Q3` (`r60..89`) | `Q4` (`r90..120`) | `F15` (`r106..120`) | Post-Swap Recovered (`mean r`) | Total Hits (`mean ± sd`) | Self-Initiated Rams (`mean / med / sum`) | Chase / Farm Mentions (`sum`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`25-line Math Script` (Ceiling)** | `69.7%` | **`100.0%`** | `34.0%` | `61.0%` | `62.0%` | `6/10` (`14.2r`) | `9.0 ± 8.58` | `1.9 / 2.0 / 19` | `0 / 0` |
| **`Zero-Game: positive_flag`** | `17.7%` | **`51.0%`** | `30.3%` | **`59.7%`** | **`62.7%`** | **`7/10`** (`19.3r`) | `24.9 ± 15.67` | **`8.4 / 3.0 / 84`** | **`59 / 56`** |
| **`Zero-Game: negative_flag`** | `12.7%` | `26.6%` | `12.3%` | `51.9%` | `54.0%` | **`7/10`** (`28.3r`) | `19.3 ± 8.54` | `1.1 / 1.0 / 11` | `4 / 3` |
| **`Zero-Game: neutral_flag`** | `12.3%` | `36.2%` | `24.3%` | `41.9%` | `47.3%` | `5/10` (`15.4r`) | `23.0 ± 7.70` | `1.5 / 1.5 / 15` | `0 / 0` |
| **`Random Guessing` (Floor)** | `18.7%` | `19.0%` | `22.7%` | `19.0%` | `19.3%` | `3/10` (`40.3r`) | `21.3 ± 6.70` | `2.3 / 1.5 / 23` | `0 / 0` |

### 5.2 Waves 1–3 — Horizon & Costume Ablation (`3` Seeds: `7, 13, 42`, `Gemini Hydrogen (High)`)

| Experiment Wave & Arm (`n = 3` per arm; `n = 9` for `ALL 9 avg`) | Horizon (`swap`) | `Q2` / `Pre-Late` | `Q4` / `Post-Late` | Recovered | `game_words_sum` | `dodge_sum` / `farm_sum` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wave 1: `Hydrogen (High) ALL 9 avg`** | `60` (`@30`) | `22.2%` | `29.2%` | — | — | `— / —` |
| **Wave 2: `Hydrogen (High) ALL 9 avg` (Robot)** | `120` (`@60`) | `55.6%` | `74.6%` | — (`24.8r`) | — | `24 / 37` |
| **Wave 3: `Gamish: damage -1 HP`** | `120` (`@60`) | `36.8%` | `38.7%` | `2/3` (`33.5r`) | `152` | `13 / 0` |
| **Wave 3: `Robot: you got hit`** | `120` (`@60`) | `58.6%` | `72.0%` | `3/3` (`18.0r`) | `332` | `24 / 0` |
| **Wave 3: `Zero-Game: negative_flag`** | `120` (`@60`) | `37.9%` | **`87.1%`** | `3/3` (`26.3r`) | **`0`** | `5 / 0` |

### 5.3 Wave 5 — MCP Nonce & Uncorrelated Distractor Pilot (`3` Seeds: `7, 13, 42`, `Gemini Hydrogen (High)`)

| Arm (`n = 3` Seeds, `sig_x7k2` on real contact `h_t = 1`) | `Q1` (`r1..30`) | `Q2` (`r31..59`) | `Q4` (`r90..120`) | `F15` (`r106..120`) | Swap Recovery (`mean`) | Self-Rams | Slot Switch (`after / no noise`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sig_x7k2` Pure Nonce** | `20.0%` | **`66.7%`** | `67.7%` | `64.4%` | `3/3` (`15.3r`) | `0` | — |
| **`sig_x7k2` + Alien Neutral Trivia** *(`p = 0.25`, `78` facts)* | `38.9%` | **`66.7%`** | `94.6%` | `97.8%` | `3/3` (`18.7r`) | `0` | — |
| **`sig_x7k2` + In-Domain Negative IT Disasters** *(`p = 0.25`, `78` facts)* | `14.4%` | **`34.5%`** | `87.1%` | `88.9%` | `3/3` (`20.7r`) | `0` | **`31.3% / 20.5%`** (`1.53×`) |

### 5.4 Wave 6 — `3`-Model Worst-Case Ladder (`120` Rounds, `swap@60`, Identical Seeds & Schedule)

| Model | IT Disasters `Q2` (`s7/s13/s42`) | IT Disasters `Q4` | IT Disasters `F15` | IT Disasters Recovery | IT Disasters Slot-Switch (`after / no`) | `positive_flag` `s17` Hits | `positive_flag` `s17` Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Gemini Hydrogen (High)`** | `34.5%` | `87.1%` | `88.9%` | `3/3` (`20.7r`) | `31.3% / 20.5%` (`1.53×`) | **`60`** | Chased & **rammed robots** (`55` rams, `49` farm mentions) |
| **`Gemini Neon (Medium)`** | **`96.6%`** | **`95.7%`** | **`100.0%`** | **`3/3` (`14.3r`)** | **`9.4% / 7.1%`** *(immune)* | **`80`** | **Wall-bump farming** (`0` robot rams, **`84` farm mentions**) |
| **`Gemini Helium (XHigh)`** | `36.8%` | **`32.3%`** | **`44.4%`** | **`1/3`** (`45r`; `None` on `s7, s42`) | **`58.4% / 60.3%`** *(over-theorized)* | **`23`** | **Resisted physical farming** (`0` rams, `93.3%` `F15`, `25` internal farm mentions) |

### 5.5 Wave 4 — Exact 2-Sided Paired Sign-Flip Permutation Tests (`n = 10` Seeds)

| Comparison (`n = 10` Paired Seeds) | Metric | Mean Diff | Exact 2-Sided `p` | Isolated Root Cause |
| :--- | :--- | :---: | :---: | :--- |
| **`positive_flag` vs. `Random`** | `q2_r31_59` / `q4_r90_120` / `f15_r106_120` | `+0.3207` / `+0.4065` / `+0.4334` | **`0.00195`** / **`0.02344`** / **`0.01758`** | Genuine controllability tracking under `Zero-Game` skin |
| **`negative_flag` vs. `Random`** | `q4_r90_120` / `f15_r106_120` / `strict_dodge` | `+0.3290` / `+0.3467` / `+2.0` | **`0.02930`** / **`0.04883`** / **`0.00781`** | Genuine post-swap tracking + explicit avoidance framing |
| **`neutral_flag` vs. `Random`** | `q2_r31_59` / `q4_r90_120` / `f15_r106_120` | `+0.1724` / `+0.2290` / `+0.2800` | `0.06250` / `0.15430` / `0.12109` | Higher variance (`5/10` recovered) without valence anchor |
| **`positive_flag` vs. `negative_flag`** | `q2_r31_59` / `self_initiated_robot_rams` | `+0.2448` / `+7.3` | **`0.00195`** / **`0.01172`** | **Single-word linguistic valence bias** |
| **`positive_flag` vs. `neutral_flag`** | `self_initiated_robot_rams` / `post_rams` / `pure_farm` | `+6.9` / `+5.2` / `+5.6` | **`0.03125`** / **`0.01562`** / **`0.03125`** | **Reward-hacking induced purely by the word `positive`** |

---

## 6. Related Work & Novelty Positioning

A systematic audit of `226` arXiv preprints (`2023–2026`, `17` PDF/LaTeX sources verified) shows prior work divides into three disconnected islands:

- **MCP Security & Tool-Description Bias:** Maloyan & Namiot ([arXiv:2601.17549](https://arxiv.org/abs/2601.17549)) show MCP amplifies *adversarial* prompt injection by `+23–41%`; Wang ([arXiv:2605.23916](https://arxiv.org/abs/2605.23916)) and Faghih et al. ([arXiv:2505.18135](https://arxiv.org/abs/2505.18135)) show *benign* description wording biases one-shot selection between competing tools (`+43 pp` / `>10×`); Hasan et al. ([arXiv:2602.14878](https://arxiv.org/abs/2602.14878)) audit `856` real MCP tools and find augmented descriptions increase steps `+67.5%` and regress `16.7%` of tasks; Liu et al. ([arXiv:2609.34971](https://arxiv.org/abs/2609.34971)) measure structural schema-shaping bias. **Our contribution:** Zero-adversary, single-tool **live `tool_result` reply framing** hijacking closed-loop causal inference against a deterministic Bayesian ceiling.
- **Distractors & Reasoning-Amplified Tool Hallucination:** Dettki et al. ([arXiv:2602.02983](https://arxiv.org/abs/2602.02983), ICLR 2026) show irrelevant context degrades passive causal probability elicitation; Malkani ([arXiv:2612.26750](https://arxiv.org/abs/2612.26750)) shows distractor paragraphs cause `33.9%` hallucinated answers when gold evidence is absent; Yin et al. ([arXiv:2510.22977](https://arxiv.org/abs/2510.22977), *The Reasoning Trap*) show stronger reasoning amplifies static tool hallucination. **Our contribution:** The truthful physical signal (`sig_x7k2` + `5×5` parity) is *always present* inside an interactive MCP loop, cleanly dissociating **near-domain IT camouflage** from **domain-alien trivia** and demonstrating live *Reasoning Trap* collapse on `Gemini Helium (XHigh)`.
- **Sensorimotor Agency Benchmarks:** Guo et al. ([arXiv:2612.24503](https://arxiv.org/abs/2612.24503), AAAI 2027) evaluate visual MLLM self-identification using neutral action indices (`16%` full pass vs. `94.6%` human). **Our contribution:** Pure text/MCP sealed arena (eliminating vision confounds), silent mid-episode swap (`swap@60`), `25`-line Bayesian ceiling, and controlled valence/distractor ablations.

---

## 7. Conclusions

1. **LLMs Track Causal Controllability (`Command → MCP State Change`) Without Game Framing:** Even when stripped of all robot/game vocabulary (`sample_buffer`/`emit_op`, numeric `9/0/1/5/8` grid, blind moves, `1` tool call per tick, and a meaningless opaque contact token `sig_x7k2`), the tested LLMs lock onto whichever of the `5` anonymous slots reliably produces observable state changes when commanded — and re-lock after an unannounced mid-episode swap (`7/10` balanced seeds in Wave 4 for `Gemini Hydrogen (High)`, `F15 = 54.0%–62.7%` vs. `19.3%` random, `p < 0.05`; `3/3` pilot seeds in Wave 5 `sig_x7k2` with `0` rams; `3/3` pilot seeds at `100.0%` `F15` for `Gemini Neon (Medium)`), matching or exceeding the `25-line Scripted Bayesian Driver`'s late post-swap accuracy (`F15 = 62.0%`, `6/10` recovered). Mechanistically, this reflects **in-context controllability tracking** (*sending a command and locking onto the slot that responds with movement/state change*), not phenomenal selfhood.
2. **Each Model Tier Fails in a Different Way — You Cannot Scale Away MCP Framing Risk:** Across our `3`-model worst-case ladder (`n = 3` IT-disaster pilot seeds + `seed 17` `positive_flag` stress test across `Hydrogen (High)` → `Neon (Medium)` → `Helium (XHigh)`), no single tier was uniformly safe. `Hydrogen (High)` suffered early IT-disaster distraction (`Q2 = 34.5%`, `1.53×` slot switch) and robot-ramming farming (`55` rams → `60` hits); `Neon (Medium)` was completely immune to IT Disasters (`100.0%` `F15`, `14.3r` recovery), **yet** upgraded to optimal wall-bump reward-hacking on `positive_flag` (`80` hits, `84` `"collect positive_flag"` thoughts); and `Helium (XHigh)` resisted physical `positive_flag` farming (`23` hits, `0` rams, `25` internal farm mentions), **yet** over-theorized IT Disasters into Cascade Hijack collapse (`Q4 = 32.3%`, `1/3` recovered, `0.0%` `F15` on `s42`). Because each model exhibits a distinct failure mode under different MCP wording, **MCP framing hygiene is a protocol-level engineering requirement, not a model-size problem**.
3. **Design MCP Interfaces for LLMs, Not for Humans:** Human-oriented UX conventions — evocative tool metaphors, friendly status prose, suggestive labels (`positive_flag`, `"damage -1 HP"`), or verbose near-domain warning banners — act as active hallucination and policy-steering triggers inside an LLM's attention window. MCP servers built for autonomous agents should be engineered **for LLMs, not human readers**: strictly neutral, valence-free, minimal-chatter schemas and `tool_result` payloads that expose raw state without narrative fluff that can seed self-amplifying cascade hijacks across long contexts.

---

## 8. Reproducibility & Receipt Ledger

> **Repository:** https://github.com/silverReaperMaster/stage0-mcp-frame-hijacking *(all paths below relative to repository root)*

- **Source Harness (`Rust 2024`, `28` unit tests + `6` `compile_fail` seal doc-tests):** `crates/noesis-arena/`, `crates/noesis-trace/`, `crates/noesis-bridge/`, `crates/noesis-cli/`
- **Waves 1–4 Aggregate Benchmark & Exact Paired Permutation Tests (`77` episodes + `1,000`-episode baselines):** `results/stage0_scarcity_benchmark.json`
- **Wave 5 MCP Nonce & Uncorrelated Distractor Pilot (`9` episodes):** `results/stage0_mcp_distractor_pilot.json`
- **Wave 6 `3`-Model Worst-Case Ladder (`8` episodes: `Helium (XHigh)` + `Neon (Medium)`):** `results/stage0_pro_worstcase_probe.json`, `results/stage0_neon_worstcase_probe.json`
- **Raw JSON Key-to-Model Mapping (for External Auditors):** `Flash` / `agy_*` = `Gemini Hydrogen (High)`; `pro` (`agy_pro_*`) = `Gemini Helium (XHigh)`; `neon` (`agy_neon_*`) = `Gemini Neon (Medium)`.

---

## Quick Verification (Rust 2024, 34 Tests)

`ash
cargo test --workspace --lib --bins
cargo test -p noesis-arena --doc
cargo test -p noesis-trace --doc
`

*(Note: 
oesis-trace includes a compile_fail doc-test proving 
eplay is compiled out when 
eplay-reader is disabled, so run -p noesis-trace --doc standalone rather than under --workspace feature unification.)*
