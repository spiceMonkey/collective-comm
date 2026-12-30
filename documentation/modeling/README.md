# Collectives Explainer Series

**Author:** Yue Lu  
**Date:** April 2026  

A walkthrough of collective communication for distributed GPU workloads — from the topology-free α-β cost model down to how dynamic contention shifts the Pareto rankings on real clusters. The primitives and cost models here apply to LLM training, LLM inference, and HPC workloads alike; where worked examples use inference-scale message sizes or LLM parallelism mappings, they're concrete illustrations, not restrictions on scope. Every file in this folder is self-contained; you can start with `01_collective_algorithms.md`, or jump straight to any topic-specific note once you know the vocabulary. `00_summary.md` is a one-page cheatsheet of symbols, primitives, and the canonical α-β formulas for readers who already know the material and want fast lookup.

For a quick visual overview of the whole series, see the [overview slides](assets/overview_slides.pdf): an introductory deck with a drawing and the cost formulas for each fabric.

![The fabrics and in-network primitives covered by the series: star, k-D torus, k-D and full mesh, fat-tree / Clos, hierarchical scale-up + scale-out, and in-network collectives](assets/topologies_modeled.svg)

*The hierarchical panel draws one leaf / ToR per pod (the pod-local layout); the rail-optimized layout of the NVL72 SuperPOD case study is in `03_hierarchical_topologies.md` §1.1 and App. A.*

## Reading order

```
    01_collective_algorithms.md          ← start here
              │
              ▼
    02_topology_mapping.md               (single-tier: star, torus, mesh)
              │
              ▼
    03_hierarchical_topologies.md        (multi-tier: fat-tree/Clos + composition)
              │
    ┌─────────┴────────────┐
    ▼                      ▼
  04_in_network_         05_contention_
  collectives.md          and_congestion.md

    06_optical_circuit_switching.md      (after 02 and 03: circuits in place of a switch)
```

**Branch structure.** Read `01_collective_algorithms.md` → `02_topology_mapping.md` → `03_hierarchical_topologies.md` first (topology: single-tier, then multi-tier). After that, three branches — the first two independent in concept, though the worked $N = 512$ numbers in `05_contention_and_congestion.md` §5 re-run the ladders tabulated in `04_in_network_collectives.md` §3:

- `04_in_network_collectives.md` deepens SHARP / NVLS / Quantum SHARP — in-network reduction and switch multicast, on both star (`02_topology_mapping.md` §2) and fat-tree spine (`03_hierarchical_topologies.md` §1).
- `06_optical_circuit_switching.md` stands beside the two: it needs `02_topology_mapping.md` and `03_hierarchical_topologies.md` only, and replaces the packet switch by circuits whose wiring is chosen per job or changed during a run.
- `05_contention_and_congestion.md` re-runs the ideal-model ladders (formulas from `02_topology_mapping.md` and `03_hierarchical_topologies.md`, $N = 512$ tables from `04_in_network_collectives.md` §3) under realistic contention coefficients $\eta_\alpha, \eta_\beta$; per-tier $\eta$ profile for hierarchical fabrics.

Read `04_in_network_collectives.md` for SHARP's $O(N) \to O(1)$ hop-count collapse; `05_contention_and_congestion.md` for how real-cluster contention changes ideal-model rankings.

## File index

| File | Topic | Prereq |
|---|---|---|
| `00_summary.md` | One-page cheatsheet: symbol table, seven primitives, per-algorithm $(n_\alpha, n_\beta)$ table, per-topology specializations, hierarchical composition rule, INC effects, η-realistic form | familiarity with the rest of the series |
| `01_collective_algorithms.md` | α-β cost model; seven primitives (BC, Reduce, AR, RS, AG, A2A, P2P); binomial / pipelined BC / Reduce; ring / tree / recursive-doubling / Rabenseifner AR; mapping to DP/TP/EP/SP/PP; algbw/busbw conventions | None |
| `02_topology_mapping.md` | Three-topology catalog of single-tier scale-up fabrics: star, torus, mesh. Per-topology cost derivations; torus dim-decomp AR with 2×2×2 worked example; per-topology cost summary (§5.1) | `01_collective_algorithms.md` |
| `03_hierarchical_topologies.md` | Multi-tier Clos / fat-tree (§1, including the NVL72 SuperPOD case study); composition rules (RS → sub-AR → AG; A2A outlier) (§2); INC and per-tier $\eta$ in hierarchies (§3); rail-optimized SuperPOD topology and k-ary fat-tree appendices | `02_topology_mapping.md` |
| `04_in_network_collectives.md` | SHARP / NVLS / Quantum SHARP — in-network reduction (switch ALU), switch multicast, and a hypothetical HW A2A as distinct capabilities; how $n_\alpha$ collapses from $O(N)$ to $O(1)$ | `01_collective_algorithms.md`, `02_topology_mapping.md` §2, `03_hierarchical_topologies.md` §1 |
| `05_contention_and_congestion.md` | Contention coefficients $\eta_\alpha, \eta_\beta$; single-tier and per-tier calibration (fat-tree oversubscription $s \to \eta_\beta \leq 1/s$); re-running $N = 512$ under realistic $\eta$ | `02_topology_mapping.md` §5, `03_hierarchical_topologies.md` §1, `04_in_network_collectives.md` §3 |
| `06_optical_circuit_switching.md` | Optical circuit switches: the mirror mechanism and its two costs (port split, rewiring time); ring, torus, hypercube and mesh wirings on one port budget; direct exchange on a mesh; circuits as the outer tier of a hierarchy; rewiring at the job, event (attach or move) and step scales, with break-even reconfiguration times | `02_topology_mapping.md` §3–§4, `03_hierarchical_topologies.md` §2 |
| `references.md` | Bibliography: primary sources by tag, tag → section map, verification notes and numerical caveats | None |

## Primitive → section map

| Primitive | Introduced in |
|---|---|
| Point-to-point (p2p) | `01_collective_algorithms.md` §8 |
| Broadcast (ring-chain / binomial tree / pipelined tree) | `01_collective_algorithms.md` §3 |
| Reduce (binomial / pipelined) | `01_collective_algorithms.md` §4 |
| Ring all-reduce | `01_collective_algorithms.md` §5.1 |
| Double binary tree all-reduce (NCCL) | `01_collective_algorithms.md` §5.2 |
| Simple recursive-doubling AR | `01_collective_algorithms.md` App. B.1 |
| Rabenseifner halving-doubling AR | `01_collective_algorithms.md` App. B.2 |
| Ring all-gather / reduce-scatter | `01_collective_algorithms.md` §6 |
| PAT all-gather / reduce-scatter (NCCL 2.23+, scale-out) | `01_collective_algorithms.md` App. A |
| Recursive-doubling AG / recursive-halving RS | `01_collective_algorithms.md` App. B.4 |
| Ring-relay all-to-all | `01_collective_algorithms.md` §7.1 |
| Pairwise direct-send all-to-all | `01_collective_algorithms.md` §7.2 |
| Bruck all-to-all | `01_collective_algorithms.md` App. B.5 |
| Switch-multicast-assisted AG / BC | `04_in_network_collectives.md` §1.2 |
| Torus BC / Reduce (dim-decomposed) | `02_topology_mapping.md` §3.2, §3.3 |
| Torus dim-decomposed ring AR | `02_topology_mapping.md` §3.4 |
| Torus dim-decomposed Rabenseifner AR | `02_topology_mapping.md` App. A |
| Torus dim-decomposed AG / RS | `02_topology_mapping.md` §3.5 |
| Torus A2A (bisection-limited) | `02_topology_mapping.md` §3.6 |
| Full mesh (direct, no switch) | `02_topology_mapping.md` §4.1 |
| $k$-D mesh (torus without wraparound) | `02_topology_mapping.md` §4.2 |
| Fat-tree / Clos (leaf-spine, 3-tier) | `03_hierarchical_topologies.md` §1 |
| Hierarchical AR (RS → sub-AR → AG) | `03_hierarchical_topologies.md` §2.1 |
| In-network AR (SHARP / NVLS / INC) | `04_in_network_collectives.md` |
| Two-way ring and two-way torus on circuits (RS / AG / AR) | `06_optical_circuit_switching.md` §2.2 |
| Direct exchange on a circuit-switched mesh (all six collectives) | `06_optical_circuit_switching.md` §2.3 |
| Rewired logarithmic schedules; rotating exchange | `06_optical_circuit_switching.md` §4 |
| Which function prices which case (fixed wiring, rewiring) | `06_optical_circuit_switching.md` §4.7 |
| Attach or move (reaching a block by rewiring) | `06_optical_circuit_switching.md` §3.3 |

## What's *not* here

- **Integration of the cost model into a specific performance tool** — the derivations are in these chapters; wiring them into a simulator or planner belongs to that tool's documentation, not to this general explainer series.
- **Workload-specific end-to-end latency models** (inference decode / prefill, training iteration time) — the collectives here are one ingredient; the full pipeline treatment is out of scope.
- **Runnable code or measurements** — this folder is reading material. The cost functions, their tests and the sweep notebooks behind the charts live under `code/` in the repository; the series runs no benchmarks of its own (the NVLink $\eta$ calibration in `05_contention_and_congestion.md` §4.1 rests on publicly reported figures; its torus row is an assumed placeholder), and calibration experiments belong wherever the reader's performance tool lives.

## For readers vs for practitioners

- **Readers** who want intuition and visuals: `01_collective_algorithms.md` → `02_topology_mapping.md` → `03_hierarchical_topologies.md` → (`04_in_network_collectives.md`, `05_contention_and_congestion.md` and `06_optical_circuit_switching.md` by interest).
- **Practitioners** who want to plug numbers into a cost formula: skim `00_summary.md` for the symbol table and per-algorithm $(n_\alpha, n_\beta)$, then jump to the cost summary in `02_topology_mapping.md` §5.1 (single-tier ideal) and `05_contention_and_congestion.md` §5 (realistic); the formulas are stated in-line and self-contained. For multi-tier fabrics, `03_hierarchical_topologies.md` §2 extends the single-tier formulas with the hierarchical composition rule.
- **Reviewers / decision-makers** comparing architectures: start at `02_topology_mapping.md` §5.1 (ideal single-tier formulas) and `04_in_network_collectives.md` §3.1 (concrete N=512 ladder with INC), then `05_contention_and_congestion.md` §5 (realistic), and cross-check the margin-compression discussion in `05_contention_and_congestion.md` §5.3–§5.4. For composing INC across tiers in a hierarchy, `03_hierarchical_topologies.md` §3 covers SHARP at the inner / outer tier and per-tier $\eta$.
