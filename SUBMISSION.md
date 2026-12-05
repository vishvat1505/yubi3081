# Problem 3: Adversarial Market-Making Agent

**Candidate Name:** VISHVA T 

**Institution & Roll Identifier:** COLLEGE OF ENGINEERING GUINDY | 2023103081

**GitHub Repository Link:** https://github.com/vishvat1505/yubi3081

**Target Commit Hash:** ce869542fba4871aa1bb90525ef1255d44c4ffaa

## 1. Problem Definition

Market makers earn spread but suffer adverse selection and inventory risk. The agent must quote profitably without breaching safety limits, even with faulty data or execution.

## 2. Solution Approach

User steps:

1. Run `make run`, or `docker build -t market-maker .` then `docker run --rm -p 127.0.0.1:8000:8000 market-maker`.

2. Open http://localhost:8000: the system has trained the model, simulated, compared strategies and benchmarked.

3. Rerun scenarios or upload CSV data.

4. `make evaluate` reproduces section 6; `make check` verifies; `make status-csv` creates status examples.

Trade-offs: modular monolith (deterministic); logistic regression over reinforcement learning (interpretable); standard-library dashboard (two runtime dependencies).

## 3. User Interface

Seven sections: summary, market, decisions with reasons, graphs, risk, trade history, final report. Agent status is QUOTING, STALE or HALTED. It reads only engine output.

## 4. Architecture & Technical Approach

Reservation price r = fair − (q/lot)·γσ²τ. Half-spread = \[γσ²τ + (2/γ)ln(1+γ/k)\]/2. The adaptive strategy tilts fair value by book imbalance and p\_up − p\_down, widens the threatened side, shrinks size, and withdraws a side above the toxicity threshold unless it reduces inventory.

Toxicity: P(mid moves ≥3 ticks against a side within 5 steps), one L2 logistic regression with mirrored features, fitted by Newton's method.

Structures: price-level deques with a sorted price list (price-time priority); dictionaries for order and execution-ID lookup; integer ticks and micro-tick cash; O(1) rolling variance.

## 5. Invariants, Concurrency & Edge Conditions

- |inventory| ≤ limit after every fill, assuming all live and cancel-pending orders can fill.

- Each execution ID changes cash and inventory at most once.

- Cash and inventory reconcile exactly with the fill log.

- No quotes on stale data or after a kill-switch trip; sent bid \< ask.

Single-threaded engine with a fixed event order; parallelism only across independent sessions. Tests cover Hypothesis-randomised seeds, limits, cancel latency and duplicate rates; informed flow, shocks, thin books, one-sided pressure; lost, duplicate, reordered and crossed data; extreme jumps; malformed uploads.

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


Adaptive is **not** uniformly better: it gives up P&L in calm, shock, inventory and execution scenarios by quoting defensively.

Classifier, held-out seeds: ROC-AUC 0.784 (rule 0.751), Brier 0.133 (rule 0.151, constant 0.178). At threshold 0.7: precision 0.85, recall 0.17. Calibration is weaker at the extremes.

Ablation (adaptive P&L, logistic / rule / none): normal 96/122/165; toxic 737/785/43; combined 595/510/103. The toxicity signal matters under toxic flow, but logistic beats the simple rule only in the combined case, despite better classification scores.

This maker-friendly simulator does not predict real profitability.

## 7. Trade-offs & Scalability

Full history is retained, so memory grows linearly. Most step time is simulating background liquidity. Cyclic garbage collection is paused in the loop. At 10× scale: stream records to disk, keep running aggregates, maintain per-level totals, shard by instrument with one writer each, and port the book to Rust only if profiling justifies it. The kill switch does not flatten inventory; exposure is enforced at order entry only. No walk-forward parameter optimisation or live-agent tournament adapter exists.

## 8. AI Assistance Audit Log

Tool: Anthropic Claude (Claude Code) generated code, tests and documentation.

1. **Optimistic fill bias.** Generated code rejected new background orders that crossed a stale agent quote, shielding the agent from being picked off. Fix: they now trade against it.

2. **Event-order bug from that fix.** Pick-off fills were applied after cancel acknowledgements, so a fill hit a cancelled order. The overfill invariant raised; fill reports are now applied first.

3. **Latency spikes.** The 1M-step run showed a 2.1 s maximum decision latency. Cyclic GC over retained history was the suspected cause; pausing it cut the maximum to 76 ms.

4. **Parser crash.** Hypothesis found that a bare carriage return raised `csv.Error` instead of a validation error. It is now converted and regression-tested.

