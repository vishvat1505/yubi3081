# Problem 3: Adversarial Market-Making Agent

**Candidate Name:** VISHVA T

**Institution & Roll Identifier:** COLLEGE OF ENGINEERING GUINDY   |  2023103081

**GitHub Repository Link:**  [https://github.com/vishvat1505/yubi3081](https://github.com/vishvat1505/yubi3081)

**Target Commit Hash:** ce869542fba4871aa1bb90525ef1255d44c4ffaa

## 1. Problem Definition

Market makers earn spread but suffer adverse selection and inventory risk. The agent must quote profitably without breaching safety limits, even with faulty data or execution.

## 2. Solution Approach

User steps: run `make run`, or `docker build -t market-maker .` then `docker run --rm -p 127.0.0.1:8000:8000 market-maker`; open http://localhost:8000; switch strategies (section 3). `make evaluate` reproduces section 6; `make check` verifies.

Trade-offs: deterministic monolith; interpretable logistic regression over reinforcement learning; standard-library dashboard.

## 3. User Interface

Seven dashboard sections read only engine output.

### Reviewer guide: switching strategies and statuses

Strategies: `fixed` (constant spread), `inventory` (inventory skew), `avellaneda` (Avellaneda–Stoikov), `adaptive` (default; toxicity-aware).

Set **Data source**, **Strategy**, **Scenario**, **Seed 42**, then **Run simulation**. CSV inputs are in `data/status_examples/` (recreate: `make status-csv`).

| Upload CSV | Strategy | Scenario | Expected |
| - | - | - | - |
| `input_normal.csv` | adaptive | normal | QUOTING |
| `input_normal.csv` | adaptive | data\_failure | STALE rows in decisions; 78 stale steps |
| `input_crash.csv` | fixed, inventory or avellaneda | normal | HALTED (kill switch) |
| `input_crash.csv` | adaptive | normal | No halt; stays QUOTING |


The status card shows only the final step.

## 4. Architecture & Technical Approach

Reservation price r = fair − (q/lot)·γσ²τ. Half-spread = \[γσ²τ + (2/γ)ln(1+γ/k)\]/2. The adaptive strategy tilts fair value by book imbalance and p\_up − p\_down, widens the threatened side, shrinks size, and withdraws a side above the toxicity threshold unless it reduces inventory.

Toxicity: P(mid moves ≥3 ticks against a side within 5 steps), one L2 logistic regression with mirrored features, fitted by Newton's method.

Structures: price-level deques (price-time priority), dictionaries for order and execution IDs, integer money, O(1) rolling variance.

## 5. Invariants, Concurrency & Edge Conditions

- |inventory| ≤ limit after every fill, assuming all live and cancel-pending orders can fill.

- Each execution ID changes cash and inventory at most once.

- Cash and inventory reconcile exactly with the fill log.

- No quotes on stale data or after a kill-switch trip; sent bid \< ask.

Single-threaded fixed event order; parallel only across sessions. Tests cover randomised limits, latency and duplicates; adversarial flow, shocks, thin books; faulty data; malformed uploads.

## 6. Empirical Benchmarks

Environment: Linux x86\_64 container, 2 cores, Python 3.13, single-threaded sessions. Synthetic data; 3,000 steps; 8 evaluation seeds unseen in training; fee 0.1 bps.

| Steps | Steps/s | Decision p99 | Max |
| - | - | - | - |
| 1k | 6,448 | 135 µs | 0.46 ms |
| 100k | 6,424 | 106 µs | 12 ms |
| 1M | 6,278 | 112 µs | 76 ms |


Mean net P&L ± 95% CI:

| Scenario | Fixed | Inventory | A-S | Adaptive |
| - | - | - | - | - |
| Normal | 113±47 | 143±6 | **166±6** | 96±2 |
| Toxic flow | −285±192 | 15±9 | 58±15 | **737±84** |
| Combined | −448±169 | −419±144 | −8±63 | **595±34** |
| Volatility shock | 242±36 | **270±33** | 226±9 | 126±4 |


Adaptive is **not** uniformly better: defensive quoting costs P&L in calm, shock, inventory and execution scenarios.

Classifier, held-out seeds: ROC-AUC 0.784 (rule 0.751), Brier 0.133 (rule 0.151, constant 0.178). At threshold 0.7: precision 0.85, recall 0.17. Calibration is weaker at the extremes.

Ablation (adaptive P&L, logistic / rule / none): normal 96/122/165; toxic 737/785/43; combined 595/510/103. Logistic beats the rule only in the combined case.

This maker-friendly simulator does not predict real profits.

## 7. Trade-offs & Scalability

Memory grows linearly with history. Cyclic garbage collection is paused in the loop. At 10×: stream records, keep running aggregates and level totals, shard by instrument, and consider Rust only after profiling. The kill switch does not flatten inventory; exposure is enforced at order entry only. No walk-forward parameter optimisation or live-agent tournament adapter exists.

## 8. AI Assistance Audit Log

Tool: Anthropic Claude (Claude Code) generated code, tests and documentation.

1. **Optimistic fill bias.** Generated code rejected orders crossing stale agent quotes, preventing pick-offs. They now trade.

2. **Event-order bug from that fix.** Pick-off fills arrived after cancel acknowledgements; the overfill invariant raised. Fills now apply first.

3. **Latency spikes.** The 1M-step run showed a 2.1 s maximum decision latency. Cyclic GC over retained history was the suspected cause; pausing it cut the maximum to 76 ms.

4. **Parser crash.** Hypothesis found that a bare carriage return raised `csv.Error` instead of a validation error. It is now converted and regression-tested.

