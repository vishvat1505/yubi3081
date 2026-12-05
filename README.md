# Adaptive Adversarial Market-Making Agent

Yubi Engineering Campus Challenge, **Problem 3**. An automated market maker that quotes both
sides, manages inventory, detects toxic order flow and enforces risk limits.

> **Simulation only.** No exchange connectivity. All market data is synthetic.

## Contents

1. [Quick start](#1-quick-start)
2. [Command reference](#2-command-reference)
3. [Using the dashboard](#3-using-the-dashboard)
4. [Agent and order statuses](#4-agent-and-order-statuses)
5. [Input data and configuration](#5-input-data-and-configuration)
6. [Output files](#6-output-files)
7. [Architecture and execution flow](#7-architecture-and-execution-flow)
8. [Strategies and toxicity model](#8-strategies-and-toxicity-model)
9. [Risk controls and invariants](#9-risk-controls-and-invariants)
10. [Testing](#10-testing)
11. [Troubleshooting](#11-troubleshooting)
12. [Limitations](#12-limitations)

## 1. Quick start

**Linux or WSL2** (needs `make` and Python 3.11 to 3.13 with `venv`):

```bash
make run
```

**Docker** (Linux, macOS, Windows PowerShell). Run the two commands one after the other:

```bash
docker build -t market-maker .
docker run --rm -p 127.0.0.1:8000:8000 market-maker
```

Open <http://localhost:8000> after the terminal prints `Dashboard:`. Stop with `Ctrl+C`.

Both options use the **fast profile** (3 evaluation seeds, benchmark up to 10,000 steps).
The simulation pipeline took about 40 s on 2 cores; the first run also downloads dependencies.

## 2. Command reference

### Make

| Command | What it does |
|---|---|
| `make run` | Install, train, simulate, compare, benchmark, serve (fast) |
| `make run-full` | Same with 8 seeds and up to 100,000 steps, then serve |
| `make evaluate` | Full profile, then exit (for automated evaluation) |
| `make serve` | Reopen the dashboard from existing results |
| `make status-csv` | Create example CSVs for every agent and order status |
| `make test` | Run the test suite |
| `make lint` | ruff and strict mypy |
| `make check` | Lint and tests |
| `make benchmark` | Throughput up to 1,000,000 steps (several extra minutes) |
| `make data` | Regenerate the sample market CSV |
| `make docker-run` | Build the image and run it |
| `make lock` | Refresh pinned lockfiles (needs `uv`) |
| `make clean` | Delete the virtual environment, outputs and caches |
| `make run PORT=8080` | Use another port |

### Single sessions

Run `make evaluate` or `make run` once first so that the environment exists.

```bash
export PYTHONPATH=src

# Replay a CSV file
.venv/bin/python -m market_maker.main run --csv data/market_data.csv

# Generate one scenario with a chosen strategy
.venv/bin/python -m market_maker.main run --scenario toxic_flow --strategy avellaneda

# Reproduce the kill switch (HALTED); run `make status-csv` first
.venv/bin/python -m market_maker.main run \
  --csv data/status_examples/input_crash.csv --strategy fixed
```

Results go to `outputs/run/`. A CSV replay always uses the `normal` participants on the
command line; use the dashboard to combine a CSV with another scenario.

| Option | Values |
|---|---|
| `--strategy` | `fixed`, `inventory`, `avellaneda`, `adaptive` |
| `--scenario` | `normal`, `volatility_shock`, `toxic_flow`, `liquidity_shortage`, `inventory_stress`, `data_failure`, `execution_stress`, `combined` |
| `--output DIR` | Output folder (default `outputs`) |
| `--config DIR` | Folder containing `config.yaml` and `scenarios.yaml` |

### Docker extras

```bash
# Full profile with dashboard
docker run --rm -p 127.0.0.1:8000:8000 market-maker \
  python -m market_maker.main all --serve --host 0.0.0.0

# Another port
docker run --rm -p 127.0.0.1:8080:8000 market-maker

# Copy results to your machine
docker run --name mm market-maker python -m market_maker.main all
docker cp mm:/app/outputs ./outputs
docker rm mm
```

## 3. Using the dashboard

| Section | Shows |
|---|---|
| 1 Simulation Summary | Net P&L, trades, inventory, cash, risk status |
| 2 Market Information | Price, bid, ask, volumes, volatility |
| 3 Agent Decisions | Quotes, quantities, fair price, toxicity, explanation |
| 4 Performance Graphs | Price, P&L, inventory, order activity, toxicity, drawdown |
| 5 Risk Monitoring | Limits, drawdown, exposure, data age, kill switch |
| 6 Trade Execution History | Time, order ID, side, price, quantity, fill status |
| 7 Final Performance Report | P&L, Sharpe, drawdown, fill ratio, markout, latency, comparisons |

The controls at the top switch between the sample replay and a generated adversarial session.
To upload data, set **Data source** to *Upload CSV*, choose scenario, strategy, seed and file,
then press **Run simulation**. Uploads are limited to 20,000 rows and 5 MB.

## 4. Agent and order statuses

```bash
make status-csv      # writes data/status_examples/
```

### Agent status (Section 3)

| Status | Meaning | Reproduce in the dashboard (seed 42) |
|---|---|---|
| `QUOTING` | Fresh data, risk allows quoting | `input_normal.csv`, `adaptive`, `normal` |
| `STALE` | No fresh valid data for more than 3 steps; quotes withdrawn | `input_normal.csv`, `adaptive`, `data_failure` |
| `HALTED` | Kill switch tripped; no new orders | `input_crash.csv`, `fixed`, `normal` |

`STALE` is temporary, so the last row of a run may show `QUOTING`. Check *Stale steps* in
Section 5 or the decision table.

### Order status (`orders.csv`)

| Status | Meaning |
|---|---|
| `OPEN` | Resting in the book |
| `PARTIALLY_FILLED` | Part executed, remainder resting |
| `FILLED` | Fully executed |
| `PENDING_CANCEL` | Cancel sent, not yet acknowledged; can still fill |
| `CANCELLED` | Removed (may have been partly filled; see `filled`) |
| `REJECTED` | Refused by risk or exchange; see `reject_reason` |

`orders.csv` holds each order's **final** status. Partial fill events are in the trade history.

### Generated files

| File | Contents |
|---|---|
| `input_normal.csv`, `input_crash.csv` | Market data inputs you can upload |
| `agent_activity_all.csv` | Every decision from all example runs |
| `agent_quoting.csv`, `agent_stale.csv`, `agent_halted.csv` | Decisions by agent status |
| `orders_all.csv`, `orders_<status>.csv` | Orders by final status |
| `fills_partially_filled.csv`, `fills_filled.csv` | Fill events by order status after the fill |

The `run`, `input_file`, `strategy` and `scenario` columns say where each row came from.
The `generated` run uses a generated path instead of an input file.

## 5. Input data and configuration

Market CSV columns:

```
timestamp,bid_price,ask_price,bid_volume,ask_volume,last_price,trade_volume
09:30:00,99.00,101.00,500,450,100.00,100
09:30:01,99.20,101.20,550,400,100.50,120
```

Rules: `0 < bid < ask`, non-negative integer volumes, strictly increasing timestamps (compared
as text, so zero-pad them). A bad row rejects the whole file.

**Replay semantics:** the CSV supplies price path, spread, depth and typical trade size.
Individual orders, cancels and trades are simulated around it, so the replayed quotes and
volumes differ from the file. One row is one step.

| File | Controls |
|---|---|
| `config/config.yaml` | Capital, fees, risk limits, strategy, model and evaluation settings |
| `config/scenarios.yaml` | Volatility, participants, depth, data and execution faults |

Unknown keys and out-of-range values stop the program. With Docker, rebuild after editing.

## 6. Output files

| Location | Files |
|---|---|
| `outputs/sample/`, `generated/`, `custom/`, `run/` | `summary`, `trades`, `orders`, `decisions`, `timeseries` (CSV and JSON) |
| `outputs/` | `comparison` and `benchmark` (CSV, JSON), `ablation.json`, `toxicity_model.json`, `dashboard.json` |

`custom/` is created by dashboard runs, `run/` by the `run` command.

## 7. Architecture and execution flow

```
config + CSV or scenario -> hidden price path
  each step, fixed order:
    1  background liquidity re-quotes (can pick off stale agent quotes)
    2  delayed cancel acknowledgements
    3  market data published (may be lost, duplicated, reordered, corrupted)
    4  agent: validate -> state -> toxicity -> strategy -> risk gate -> orders
    5  noise, informed and momentum traders trade (price-time matching)
    6  execution reports applied exactly once
    7  evaluator marks to market
  -> CSV / JSON -> localhost dashboard
```

| Path in `src/market_maker/` | Responsibility |
|---|---|
| `market/` | Order book, price paths, CSV loader, exchange, participants |
| `state/` | Volatility, imbalance, trade flow, returns, intensity |
| `toxicity/` | Logistic regression, rule baseline, training and evaluation |
| `strategy/` | Four strategies behind one interface |
| `risk/` | Pre-trade checks and kill switch |
| `execution/` | Order lifecycle, fills, accounting |
| `agent.py`, `engine.py` | Agent pipeline and event loop |
| `evaluation/`, `dashboard/` | Metrics, experiments, exports, web page |

## 8. Strategies and toxicity model

| Strategy | Behaviour |
|---|---|
| `fixed` | Constant half-spread around mid (baseline) |
| `inventory` | Fixed spread, skewed against inventory |
| `avellaneda` | Reservation price and spread from risk aversion and volatility |
| `adaptive` | Avellaneda-Stoikov plus imbalance, toxicity widening, sizing and withdrawal |

The toxicity score is the larger of P(price rises) and P(price falls) by at least 3 ticks in
5 steps. A logistic regression is trained at start-up on seeds separate from the evaluation
seeds, and compared with a rule baseline.

## 9. Risk controls and invariants

* Prices are integer ticks and cash integer micro-ticks.
* Inventory stays within `±max_inventory`. Negative inventory is a short position. The check
  assumes all live orders on a side fill, including those awaiting cancel.
* Each execution ID is applied once. Overfills and illegal status changes raise an error.
* Exposure is checked at order entry; later price moves do not force liquidation.
* The kill switch cancels and blocks orders but does not flatten inventory. Recovery needs an
  explicit operator reset and health checks.
* Same configuration and seed reproduce orders and fills. Latency varies by machine.

## 10. Testing

```bash
make check
```

Covers unit, integration, randomized invariant (Hypothesis), adversarial and performance tests.

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `Address already in use` | `make run PORT=8080` |
| `venv` or `ensurepip` missing | Install your system's `python3-venv` package |
| `make` not found on Windows | Use WSL2 or the Docker commands |
| Slow under WSL | Keep the project under the Linux home folder, not `/mnt/c` |
| Dashboard says to run the simulation first | `make run` or `make evaluate` |
| Docker cannot connect to daemon | Start Docker Desktop or the Docker service |

## 12. Limitations

The simulator favours market makers: noise traders pay the spread and short selling has no
borrow or margin cost. Positive P&L does **not** show real-market profitability. Parameters
were set by hand. The adaptive strategy loses to simpler ones in several scenarios
(see `SUBMISSION.md`).
