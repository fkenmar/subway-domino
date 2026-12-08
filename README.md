# Subway Domino

**What happens when a single station closure cascades across 475 stations—and can a reinforcement-learning dispatcher recover the city better than the timetable?**

### [▶ Play it live at kenmar.dev/subway](https://www.kenmar.dev/subway)

![CI](https://github.com/fkenmar/subway-domino/actions/workflows/ci.yml/badge.svg)

![Subway Domino in AI mode: 14 St-Union Sq is closed, the AI-vs-Normal scoreboard compares the AI against a Normal Schedule twin, and a service-change notice reports a 4 train held at Fulton St](docs/images/ai-vs-normal-union-sq-closure.jpg)

## Why I built this

Most RL demos stop at toy gridworlds or offline notebooks. I wanted to build a real-time operations system from first principles: take raw MTA transit data, engineer a fast deterministic simulator calibrated against real NYC subway behavior, train a policy that beats the baseline under realistic disruptions, and serve live citywide rollouts in a browser without melting a single CPU core.

Subway Domino models Manhattan, Brooklyn, Queens, and the Bronx—**28 routes, 475 stations, 424 station complexes, and ~450 AM-peak trains** (Staten Island Railway excluded). You break the network (close a station, block express tracks, or shut down a river tube) and watch a trained **MaskablePPO** dispatcher make Rail Control Center moves—holding trains, running express, short-turning, rerouting, and dispatching gap trains—side-by-side against a lockstep **Normal Schedule** twin of the exact same city.

---

## System Architecture

```mermaid
flowchart LR
  A["MTA GTFS +<br/>NY / NYC Open Data"] --> B["Deterministic Network Build<br/>(28 routes · 475 stations)"]
  B --> C["sim: Vectorized NumPy<br/>0.8 ms/tick · obs · masks"]
  C --> D["rl: MaskablePPO<br/>per-train semi-MDP GAE"]
  D --> E["ONNX Policy (opset 18)"]
  C --> F["app: FastAPI + WebSockets<br/>4 Hz binary frames (~5 KB)"]
  E --> F
  F --> G["Next.js 16 + React 19<br/>60 fps Canvas 2D Map"]
```

1. **Network Build (`backend/scripts/build_nyc_network.py`):** Converts MTA GTFS static data, `data.ny.gov` station/ridership datasets, and NYC Open Data borough boundaries into deterministic graph files—inferring express tracks from timetable overtakes and adding crossovers, turnbacks, interlockings, and 10 yards.

2. **Vectorized Simulator (`sim`):** Pure NumPy with 10-second ticks (**~0.8 ms per citywide tick**), modeling fixed-block and CBTC signaling plus a fluid passenger model with wait-age histograms. Training and serving share the exact same observation builder, action masks, and cost function.


| Calibration Measure | Simulator | Real NYC Subway |
| :---- | :---- | :---- |
| Average train speed (incl. stops) | 27.6 km/h | ~27 km/h |
| Median dwell | ~26 s | — |
| Average wait, no disruption (AM peak) | ~3.1 min | — |



3. **Serving (`app`):** Single-worker FastAPI + WebSocket server running up to 40 concurrent sessions (each with its own simulator and Normal twin), sharing one read-only network graph and one `onnxruntime` CPU session. Streams **~5 KB binary frames at 4 Hz** with a CPU governor, load-tested to 40 sessions on 1 CPU core in a **356 MB** Docker image.

4. **Frontend (`frontend`):** Next.js 16, React 19, and TypeScript rendering a **60 fps Canvas 2D** map styled after NYC subway signage, with smooth track-geometry interpolation (<0.05% frame jumps).

---

## The AI Dispatcher

- **Masked Action Space (8 actions):** Every train decision masks out physically or operationally invalid moves: `Continue as scheduled`, `Hold in station`, `Run express`, `Run local`, `Skip stop`, `Short-turn (relay)`, `Reroute via compatible trunk`, and `Dispatch gap train from yard`.
- **Observation (216 floats):** 10 corridor slots × 18 features + 28 ego features + 8 validity mask bits.
- **Relative Reward (Beat the Timetable):** A Normal Schedule twin runs the identical disruption in lockstep. Reward is the delta between the AI's passenger cost (age-weighted waiting, tunnel-stuck trains/riders, platform crowding, action costs) and the twin's—directly optimizing recovery over doing nothing.
- **Per-Train Semi-MDP Credit Assignment:** Replaced an early single-trajectory version (which mixed unrelated trains) with per-train semi-MDP GAE discounted at 0.96 per sim-minute, so each train's decision bootstraps strictly from its own future states.
- **Training & Throughput:** 2-stage curriculum (3M trunk-group steps → 10M citywide steps across 1–4 disruptions, 4 demand profiles, and domain randomization). Custom NumPy rollout workers roughly doubled throughput over SB3's `SubprocVecEnv`, completing 13M steps in ~32 min on 13 workers (best checkpoint at 11.0M steps exported to ONNX; Colab notebook at [`colab/train_subway_domino_colab.ipynb`](colab/train_subway_domino_colab.ipynb)).

---

## Evaluation Results

Scored against Normal Schedule across **50 held-out scenarios** (4 demand profiles, 1–3 disruptions each; full report in [`backend/models/eval_report.md`](backend/models/eval_report.md)):

| Metric (mean over 50 scenarios) | Normal Schedule | AI Dispatcher | Change |
| :---- | ----: | ----: | ----: |
| **Total passenger cost** | 18.26M | 14.04M | **−23.1%** |
| Average wait (min) | 4.92 | 4.67 | −5.1% |
| Tunnel-stuck train-minutes | 453.8 | 329.6 | −27.4% |
| Overcrowded platform-minutes | 21.9 | 19.8 | −9.5% |
| Riders served | 356,448 | 356,880 | +0.1% |

- **86% win rate** against Normal Schedule across held-out scenarios.
- **24% of disruption-induced excess wait removed** (95% CI: 9–39%), measured against an undisrupted baseline run.
- **Honest trade-offs:** Against an evaluation-only rule-based dispatcher, the RL policy wins on total cost (**−23.1%** vs. −19.2%), excess wait (**24%** vs. 20%), and crowding, while the heuristic wins on tunnel-stuck time (−33% vs. −27.4%) and win rate (90% vs. 86%). My internal bar asked for ≥30% tunnel-stuck reduction; I shipped this checkpoint at −27.4% as the strongest of six trained configurations.

---

## Screenshots

| Break the city | Dispatch log |
| :---- | :---- |
| ![The Break the city menu, listing preset meltdowns such as Close 14 St-Union Sq, Canarsie Tube blocked and Manhattan Bridge closed](docs/images/break-the-city-presets.jpg) | ![The dispatch log showing AI service-change notices: a 5 train short-turned at Bowling Green and a 4 train held at Fulton St](docs/images/ai-dispatch-log.jpg) |

| Citywide view, Normal Schedule | Mobile, AI mode |
| :---- | :---- |
| ![The full network across Manhattan, Brooklyn, Queens and the Bronx with the Normal Schedule scoreboard](docs/images/citywide-normal-schedule.jpg) | ![The mobile layout in AI mode, with the closure at 14 St-Union Sq and a hold notice for a 6 train](docs/images/mobile-ai-dispatcher.jpg) |

---

## Run Locally & Tests

- **Backend:** ~240 fast pytest unit tests (`backend/`, excluding `slow`/`train`).
- **Frontend:** 251 unit tests + Playwright E2E (`frontend/`, `npm run screenshots`).
- Full local setup, deployment (Vercel + Railway), and architecture specs live in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Data & Credits

- **MTA GTFS static schedule:** routes, stops, trips, and shapes.
- **Open Data (`data.ny.gov`):** [MTA Subway Stations and Complexes](https://data.ny.gov/d/5f5g-n3cz) (`5f5g-n3cz`) and [MTA Subway Hourly Ridership](https://data.ny.gov/d/5wq4-mkjj) (`5wq4-mkjj`).
- **NYC Open Data:** borough boundaries for the basemap.

>
> **Fan-made simulator. Not affiliated with, endorsed by, or connected to the Metropolitan Transportation Authority (MTA).** No MTA logos are used; route colors and signage styling exist solely for map readability.

Built by [Kenmar Francisco](https://www.kenmar.dev).
