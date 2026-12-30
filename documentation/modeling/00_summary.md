# Notation and Key Equations Cheatsheet

**Author:** Yue Lu  
**Date:** April 2026  

A one-page reference for the symbols, primitives, and canonical α-β cost formulas used throughout `01_collective_algorithms.md` – `06_optical_circuit_switching.md`. Each row points to the section that derives it; equations here are stated, not justified.

# Table of Contents

1. [Symbols](#1-symbols)
2. [The seven primitives](#2-the-seven-primitives)
3. [Cost-model skeleton](#3-cost-model-skeleton)
4. [Per-algorithm costs (topology-free)](#4-per-algorithm-costs-topology-free)
5. [Per-topology specializations](#5-per-topology-specializations)
6. [Hierarchical composition](#6-hierarchical-composition)
7. [In-network collectives (INC)](#7-in-network-collectives-inc)
8. [Realistic cost: η coefficients](#8-realistic-cost-η-coefficients)
9. [Optical circuit switching](#9-optical-circuit-switching)

---

## 1. Symbols

| Symbol | Meaning | Defined in |
|---|---|---|
| $\alpha$ | per-hop latency (setup + switch traversal + propagation) | `01_collective_algorithms.md` §1 |
| $M$ | message size in bytes | `01_collective_algorithms.md` §1 |
| $\mathrm{BW}$ | per-rank port bandwidth, one direction (per-link bandwidth on a torus / mesh) | `01_collective_algorithms.md` §1; port convention in §5.2 and `02_topology_mapping.md` §2 |
| $N$ | rank count in the collective group | `01_collective_algorithms.md` §2 |
| $V_i$ | payload held by rank $i$ (size $M$) | `01_collective_algorithms.md` §2 |
| $n_\alpha$ | latency-term count (sequential synchronization hops) | `01_collective_algorithms.md` §1 |
| $n_\beta$ | bandwidth-term count (per-rank bytes moved, in units of $M$) | `01_collective_algorithms.md` §1 |
| $\mathrm{BW_{eff}}$ | effective per-rank bandwidth seen by the collective ($\mathrm{BW}/n_\beta$, accounting for dual-touch on AR) | `04_in_network_collectives.md` §1.4 |
| $D$ | network diameter (worst-case hop count between rank pair) | `02_topology_mapping.md` §1, App. B |
| $d_i$ | dim-$i$ rank count on a torus / mesh ($\prod_i d_i = N$) | `02_topology_mapping.md` §1.2, App. B |
| $d_{\max}$ | $\max_i d_i$ — controls torus A2A bisection penalty | `02_topology_mapping.md` §3.6 |
| $k$ | torus / mesh dimensionality (number of dims); also the number of switch tiers an INC operation crosses, and the port count of the switches in a $k$-ary fat-tree | `02_topology_mapping.md` §3; `04_in_network_collectives.md` §2.2; `03_hierarchical_topologies.md` App. B |
| $\alpha_{\mathrm{switch}}$ | switch cut-through latency (~100–400 ns, an estimate; the $N = 512$ worked numbers charge each INC hop the full $\alpha = 0.5\\,\mu$s) | `04_in_network_collectives.md` §1.1 |
| $s$ | fat-tree / Clos oversubscription ratio at a tier boundary ($s \geq 1$) | `03_hierarchical_topologies.md` §1 |
| $R$ | outer-tier rank count in a 2-tier hierarchy ($N = R \cdot N_{\mathrm{inner}}$) | `03_hierarchical_topologies.md` §2.1 |
| $L$ | sequential-step depth of a pipelined schedule | `01_collective_algorithms.md` App. C.3 |
| $\eta_\alpha \geq 1$ | realistic α-side contention coefficient (inflation factor) | `05_contention_and_congestion.md` §4 |
| $\eta_\beta \in (0, 1]$ | realistic BW-side contention coefficient (utilization factor) | `05_contention_and_congestion.md` §4 |
| algbw | algorithm bandwidth: $M / t$ (per-call effective rate) | `01_collective_algorithms.md` App. D |
| busbw | bus bandwidth: $C_{\mathrm{primitive}}(N) \cdot M / t$ (link-level rate) | `01_collective_algorithms.md` App. D |

---

## 2. The seven primitives

| Primitive | Group state in → out |
|---|---|
| **Broadcast (BC)** | rank 0 holds $V$ → all hold $V$ |
| **Reduce** | rank $i$ holds $V_i$ → rank 0 holds $\sum_i V_i$ |
| **All-reduce (AR)** | rank $i$ holds $V_i$ → all hold $\sum_i V_i$ |
| **Reduce-scatter (RS)** | rank $i$ holds $V_i$ (size $M$) → rank $i$ holds chunk $\sum_j V_j[\mathrm{chunk}\_i]$ (size $M/N$) |
| **All-gather (AG)** | rank $i$ holds chunk $i$ (size $M/N$) → all hold concatenation (size $M$) |
| **All-to-all (A2A)** | rank $i$ holds $N$ chunks indexed by destination → rank $i$ holds $N$ chunks indexed by sender |
| **Point-to-point (P2P)** | rank $a$ holds $V$ → rank $b$ holds $V$ |

**Identity:** $\mathrm{AR} \equiv \mathrm{RS} + \mathrm{AG}$ (both halves over the same group). Used by ring AR, Rabenseifner halving-doubling, hierarchical RS → sub-AR → AG.

---

## 3. Cost-model skeleton

Every collective cost in this series factors as

$$t \\;=\\; n_\alpha \cdot \alpha \\;+\\; n_\beta \cdot \frac{M}{\mathrm{BW}}$$

- $n_\alpha$ counts sequential hops on the algorithm's critical path.
- $n_\beta$ counts per-rank byte movement in units of $M$ (not the total fabric traffic).

A primitive's BW-side lower bound is set by the cut-through structure:

| Primitive | $n_\beta$ lower bound | Why |
|---|---|---|
| BC, Reduce | $1$ | the full $M$ leaves the root (BC) or arrives at it (Reduce) |
| AG, RS | $(N-1)/N \to 1$ | each rank ships / receives everything but its own $M/N$ share |
| AR | $2(N-1)/N \to 2$ | every byte is touched twice (RS in, AG out) — *unless* INC fuses the two halves |
| A2A | $(N-1)/N$ per rank | $N(N-1)$ pairwise-distinct chunks; per-port bound on a star, bisection-bound on a ring / torus |

---

## 4. Per-algorithm costs (topology-free)

Costs assume an abstract fully-connected fabric (every rank can reach every other in 1 hop) with one full-duplex port of bandwidth $\mathrm{BW}$ per rank. Steps are one partner per rank, except in the two-tree and DBT rows, where a rank exchanges a segment with each of its (at most four) fixed tree neighbours in one step, the segments sharing the port, and α is charged once per tree level (`01_collective_algorithms.md` App. C.4). "Raw" is the non-pipelined $P = 1$ schedule; "pipelined" is the $P \to P^{\ast}$ limit of `01_collective_algorithms.md` App. C. Topology corrections come from §5.

| Algorithm | Primitive | $n_\alpha$ | $n_\beta$ | Source |
|---|---|---|---|---|
| Ring (chain) | BC | $(N-1)$ | $(N-1)$ raw / $\to 1$ pipelined | `01_collective_algorithms.md` §3.1 |
| Binomial tree | BC | $\lceil \log_2 N \rceil$ | $\lceil \log_2 N \rceil$ raw / $\to 1$ pipelined (two-tree [SST09]) | `01_collective_algorithms.md` §3.2 |
| Ring | Reduce | $(N-1)$ | $(N-1)$ raw / $\to 1$ pipelined | `01_collective_algorithms.md` §4.1 |
| Binomial tree | Reduce | $\lceil \log_2 N \rceil$ | $\lceil \log_2 N \rceil$ raw / $\to 1$ pipelined (two-tree [SST09]) | `01_collective_algorithms.md` §4.2 |
| Ring | AR | $2(N-1)$ | $2(N-1)/N \to 2$ | `01_collective_algorithms.md` §5.1 |
| Double binary tree (DBT) | AR | $2 \lceil \log_2 N \rceil$ | $2 \lceil \log_2 N \rceil$ raw / $\to 2$ pipelined (BW-eff = BW/2) | `01_collective_algorithms.md` §5.2 |
| Recursive-halving + doubling (Rabenseifner) | AR | $2 \lceil \log_2 N \rceil$ | $2(N-1)/N \to 2$ | `01_collective_algorithms.md` App. B.2 |
| Simple recursive-doubling | AR | $\lceil \log_2 N \rceil$ | $\lceil \log_2 N \rceil$ | `01_collective_algorithms.md` App. B.1 |
| Ring | AG / RS | $(N-1)$ | $(N-1)/N \to 1$ | `01_collective_algorithms.md` §6 |
| PAT (parallel aggregated trees) | AG / RS | $\lceil \log_2 N \rceil$ | $(N-1)/N \to 1$ | `01_collective_algorithms.md` App. A |
| Recursive-doubling AG / -halving RS | AG / RS | $\lceil \log_2 N \rceil$ | $(N-1)/N \to 1$ | `01_collective_algorithms.md` App. B.4 |
| Pairwise direct-send | A2A | $(N-1)$ | $(N-1)/N$ | `01_collective_algorithms.md` §7.2 |
| Ring-relay (bidirectional ring) | A2A | $\lfloor N/2 \rfloor$ | $N/8$ (ring bisection bound; $\mathrm{BW}$ per ring link, two links per rank; $N \geq 3$ — a 2-rank ring is a single link, with coefficient $1/2$; $n_\alpha$ counts hops of the longest path with chunks streamed back to back, a different convention from pairwise's one α per chunk — `01_collective_algorithms.md` §7.3) | `01_collective_algorithms.md` §7.1; `02_topology_mapping.md` §3.6 |
| Bruck (log-round) | A2A | $\lceil \log_2 N \rceil$ | $\lceil \log_2 N \rceil / 2$ | `01_collective_algorithms.md` App. B.5 |

**Headline AR formulas:**

$$t_{\mathrm{ring\\,AR}} \\;=\\; 2(N-1)\\,\alpha \\;+\\; \frac{2(N-1)}{N} \cdot \frac{M}{\mathrm{BW}}$$

$$t_{\mathrm{tree\\,AR}} \\;=\\; 2\lceil \log_2 N \rceil \\,\alpha \\;+\\; 2\\,\frac{M}{\mathrm{BW}}$$

(Pipelined, single-port form: each rank is interior in one tree and a leaf in the other, so it moves $2M$ through its one port. With a dedicated full-BW link per tree edge (up to 4 per rank) both DBT BW coefficients halve; real DBT sits above the pipelined floor — `01_collective_algorithms.md` §5.2–§5.3.)

---

## 5. Per-topology specializations

Single-tier scale-up fabrics. AR formula entries; AG / RS halve both terms; BC / Reduce hit $M/\mathrm{BW}$ under pipelining and inherit the topology's α term.

| Topology | $n_\alpha$ (AR) | $n_\beta$ (AR) | A2A BW term | Source |
|---|---|---|---|---|
| Star (single switch) | $2(N-1)$ ring / $2 \lceil \log_2 N \rceil$ DBT | $2(N-1)/N$ ring / $2$ DBT | $(N-1)/N \cdot M/\mathrm{BW}$ pairwise | `02_topology_mapping.md` §2 |
| Torus ($k$-D, $\prod d_i = N$, dim-decomposed ring) | $2 \sum_i (d_i - 1)$ | $2(N-1)/N \to 2$ | $(d_{\max}/8) \cdot M/\mathrm{BW}$ ($1\times$ at $8^3$, $2\times$ at $16^3$; a size-2 dimension counts $1/2$ rather than $d_i/8$, which matters only when $d_{\max} \leq 3$) | `02_topology_mapping.md` §3.4, §3.6 |
| Torus dim-decomposed Rabenseifner (algorithmic-step counts for an any-to-any substrate; on ring wiring they hold as physical-hop counts only up to $d_i = 4$, where a 4-ring is a 2-cube — AWS Neuron's RDH algorithm treats Trainium's 2D torus as a 4D hypercube [NEURON-CC]. For $d_i \geq 8$ some partners are more than one hop apart, so the per-hop α count rises and multi-hop exchanges share links: at $d_i = 8$, at best 5 hops per dim-phase instead of 3 and a per-dim BW coefficient of $5/4$ instead of $7/8$. See the App. A caveat) | $2 \sum_i \lceil \log_2 d_i \rceil$ | $2(N-1)/N \to 2$ | — | `02_topology_mapping.md` App. A |
| Full mesh (serial port slots; for links driven at once see §9) | identical to star at $\alpha \to \alpha_{\mathrm{link}}$ | $2(N-1)/N \to 2$ | $(N-1)/N \cdot M/\mathrm{BW}$ | `02_topology_mapping.md` §4.1 |
| $k$-D mesh (no wraparound) | $2 \sum_i (d_i - 1)$ | $2(N-1)/N \to 2$ | $(d_{\max}/4) \cdot M/\mathrm{BW}$ — 2× worse than torus | `02_topology_mapping.md` §4.2 |

Bisection: torus $\mathrm{BW}\_{\mathrm{bisect}} = (2N/d_{\max}) \cdot \mathrm{BW}$; fat-tree $N \cdot \mathrm{BW} / (2s)$ at oversubscription $s$.

---

## 6. Hierarchical composition

Multi-tier Clos / fat-tree. Two-tier AR with $R$ outer ranks each containing $N/R$ inner ranks decomposes as **inner RS → outer sub-AR → inner AG**:

$$t_{\mathrm{AR}}^{\mathrm{hier}} \\;=\\; t_{\mathrm{RS,inner}}(M) \\;+\\; t_{\mathrm{AR,outer}}\\!\left(\tfrac{M\\,R}{N}\right) \\;+\\; t_{\mathrm{AG,inner}}(M)$$

The middle phase ships the *telescoped* payload $MR/N$ — which is why hierarchical AR scales: the costliest tier (typically outer) carries less data.

**Oversubscription at a tier boundary** multiplies by $s$ the BW term of the traffic that crosses that boundary (equivalent to $\eta_\beta = 1/s$ on cross-tier traffic); traffic that stays below the boundary — same-leaf traffic — is unaffected. For an outer sub-AR whose traffic all crosses the oversubscribed boundary:

$$t_{\mathrm{BW,outer}} \\;=\\; n_\beta^{\mathrm{outer}} \cdot s \cdot \frac{M\\,R/N}{\mathrm{BW}\_{\mathrm{outer}}}$$

with $n_\beta^{\mathrm{outer}}$ the outer sub-AR's own coefficient ($2(R-1)/R$ for a ring).

**AG and RS are the two halves of AR:** $\mathrm{RS} \equiv$ inner RS → outer RS and $\mathrm{AG} \equiv$ outer AG → inner AG. In both, the outer tier ships only the telescoped $MR/N$, and each costs half of the hierarchical AR.

A2A is the outlier: it cannot telescope — each rank still ships its full $(N-1)/N \cdot M$ bytes, of which $(1 - 1/R) \cdot M$ cross the tier boundary at the outer tier's rate. See `03_hierarchical_topologies.md` §2.2.

---

## 7. In-network collectives (INC)

INC moves the reduction or replication into the switch ASIC (NVLS / Quantum SHARP / Tomahawk Ultra). On a single-switch star, $n_\alpha$ collapses from $O(N)$ or $O(\log N)$ down to $2$ for every INC primitive (one hop into the switch, one hop out; α-speedups below are quoted at equal per-hop α), and AR uniquely also gets a BW-eff doubling because the switch fuses the reduce and broadcast halves.

| Primitive | Required HW | α term (INC) | $\mathrm{BW_{eff}}$ (INC) | Speedup vs software |
|---|---|---|---|---|
| AR | switch ALU + multicast xbar | $\sim 2\\,\alpha_{\mathrm{switch}}$ | $\mathrm{BW}$ (vs SW $\mathrm{BW}/2$) | α: $\sim (N-1)$ or $\log_2 N$ ×; BW: **2×** |
| Reduce | switch ALU | $\sim 2\\,\alpha_{\mathrm{switch}}$ | $\mathrm{BW}$ | α: $\sim \log_2 N / 2$ ×; BW: 1× |
| RS | switch ALU | $\sim 2\\,\alpha_{\mathrm{switch}}$ | $\mathrm{BW}$ | α: $\sim (N-1)/2$ ×; BW: 1× |
| AG | multicast xbar | $\sim 2\\,\alpha_{\mathrm{switch}}$ | $\mathrm{BW}$ | α: $\sim (N-1)/2$ ×; BW: 1× |
| BC | multicast xbar | $\sim 2\\,\alpha_{\mathrm{switch}}$ | $\mathrm{BW}$ | α: $\sim \log_2 N / 2$ ×; BW: 1× |
| A2A | crossbar scatter-gather (HW A2A; hypothetical) | $\sim 2\\,\alpha_{\mathrm{switch}}$ | $\mathrm{BW}$ (per-port bound) | α: $\sim (N-1)/2$ ×; BW: 1× |

**Scope.** SHARP-class INC is single-switch-domain (NVLS) or SHARP-enabled aggregation tree (Quantum SHARP). HW A2A is a what-if primitive — no vendor documents an all-to-all collective executed in a shipping switch (the nearest are an undefined "ScatterGather" operation in Quantum-X800's SHARPv4 and an `MPI_Alltoall` hardware engine that NVIDIA lists for the ConnectX-8 SuperNIC — in the adapter, not the switch [QX800]; `04_in_network_collectives.md` §1.3). Traffic that leaves the switch domain needs NVLS paired with IB SHARP or with a software tree (NCCL 2.18.1 and later), or falls back to software DBT / ring (`04_in_network_collectives.md` §2.1).

---

## 8. Realistic cost: η coefficients

Ideal-formula upper bounds inflate to realized cost via two scalar coefficients per (fabric, primitive):

$$t_{\mathrm{realized}} \\;=\\; \eta_\alpha \cdot n_\alpha \cdot \alpha \\;+\\; n_\beta \cdot \frac{M}{\eta_\beta \cdot \mathrm{BW}}$$

with $\eta_\alpha \geq 1$ and $\eta_\beta \in (0, 1]$.

| Fabric / regime | $\eta_\alpha$ | $\eta_\beta$ | Calibration source |
|---|---|---|---|
| Crossbar (NVLink + NVSwitch, no SHARP) | 1.00 | 0.80 | community-reported AR busbw ≈ 360 of 450 GB/s on 8-GPU NVLink4 servers |
| NVLS (NVLink SHARP, in-network reduction) | 1.00 | 0.52 | community-reported NVLS busbw ≈ 470 vs ≈ 360 GB/s without (1.3× lift) |
| Torus (assumed placeholder: concurrent groups sharing links, mild layout penalty) | 1.20 | 0.60 | not a measurement: 0.60 ≈ 1/1.63 borrows its size from TPU v4's twisted-vs-regular torus all-to-all throughput ratio on a 4 × 4 × 8 slice (a wiring effect, not contention) [TPU-V4]; 1.20 is an assumed 20% latency inflation with no public source; a fully off-prefix placement is not covered (`05_contention_and_congestion.md` §3.1) |
| Fat-tree / Clos upper tier at oversubscription $s$ | 1.10–1.30 | $\min(\eta_\beta^{\mathrm{hw}}, 1/s)$ | structural (`05_contention_and_congestion.md` §4.2) |

**Per-tier η in a hierarchy.** Each phase of the §6 hierarchical decomposition uses its own tier's $(\eta_\alpha^{\mathrm{tier}}, \eta_\beta^{\mathrm{tier}})$.

See `05_contention_and_congestion.md` §4 for the full calibration profile and §5 for the realistic re-run of the $N = 512$ ladder.

---

## 9. Optical circuit switching

A held circuit is a link; the switch is charged only through the port split and the rewiring time (`06_optical_circuit_switching.md`). $G$ is the group size ($N$ in §1–§8); $p$ ports of rate $b$ per rank, $B = p\\,b$ ($p$ even); $w$ partners wired, $k$ circuits on each; $s = \lceil \log_2 G \rceil$; $t_{\mathrm{R}}$ the dark time of a rewired port; one $\alpha_{\mathrm{link}}$ per step, however many partners the step drives (the tables of `06_optical_circuit_switching.md` §2.2, §2.6 and §4.6 also show one per partner). ($k$ and $s$ have these meanings in this section only.)

$$\mathrm{BW}\_{\mathrm{pair}} = \left\lfloor \frac{p}{w} \right\rfloor b \qquad\qquad t_{\mathrm{rewired}} = t_{\mathrm{alg}}(\alpha_{\mathrm{link}},\\; k\\,b) + n_{\mathrm{R}}\\,t_{\mathrm{R}}$$

Fixed wiring is the case $n_{\mathrm{R}} = 0$ of the same cost. The functions for both cases are listed in `06_optical_circuit_switching.md` §4.7.

| Wiring / schedule | Primitive | $n_\alpha$ | BW term | Rewirings | Source |
|---|---|---|---|---|---|
| Ring, both ways ($p \ge 2$) | RS / AG (AR: twice) | $\lfloor G/2 \rfloor$ | $(G-1)/G \cdot M/B$ | 0 | `06_optical_circuit_switching.md` §2.2 |
| Torus of $D$ dimensions, both ways ($p \ge 2D$) | RS / AG (AR: twice) | $\sum_i \lfloor d_i/2 \rfloor$ | $(G-1)/G \cdot M/(2 \lfloor p/(2D) \rfloor b)$ | 0 | `06_optical_circuit_switching.md` §2.2 |
| Hypercube ($p \ge \lceil \log_2 G \rceil = s$) | AR (Rabenseifner) | $2s$ | $2(G-1)/G \cdot M/(\lfloor p/s \rfloor b)$ | 0 | `06_optical_circuit_switching.md` §2.2 |
| Mesh, direct exchange ($p \ge G-1$) | RS / AG / A2A | $1$ | $(M/G)/\mathrm{BW}\_{\mathrm{pair}}$ | 0 | `06_optical_circuit_switching.md` §2.3 |
| Mesh, direct exchange | AR | $2$ | $2\\,(M/G)/\mathrm{BW}\_{\mathrm{pair}}$ | 0 | `06_optical_circuit_switching.md` §2.3 |
| Mesh, scatter then exchange ($G \ge 3$) | BC / Reduce | $2$ | $2\\,(M/G)/\mathrm{BW}\_{\mathrm{pair}}$ raw / $(M/(G-1))/\mathrm{BW}\_{\mathrm{pair}}$ pipelined | 0 | `06_optical_circuit_switching.md` §2.3 |
| Stacked, window $w = \lfloor p/k \rfloor$ | AG / RS (rec. doubling / halving) | $s$ | $(G-1)/G \cdot M/(k\\,b)$ | $\lceil s/w \rceil - 1$ | `06_optical_circuit_switching.md` §4.2 |
| Stacked, window $w$ | AR (Rabenseifner) | $2s$ | $2(G-1)/G \cdot M/(k\\,b)$ | $2(\lceil s/w \rceil - 1)$ | `06_optical_circuit_switching.md` §4.2 |
| Rotating exchange, $n_{\mathrm{c}} = \lceil (G-1)/p \rceil$ rounds ($\lceil G/p \rceil$ when $G$ and $p$ are both odd) | RS / AG / A2A (AR: twice) | $n_{\mathrm{c}}$ | $(n_{\mathrm{c}} - 1 + 1/c)\\,(M/G)/b$, with $c = \lfloor p/r \rfloor$ circuits per pair in the one short round, $r = (G-1) - (n_{\mathrm{c}}-1)\\,p$ ($G - (n_{\mathrm{c}}-1)\\,p$ when $G$ and $p$ are both odd and $n_{\mathrm{c}} \ge 2$) | $n_{\mathrm{c}} - 1$ | `06_optical_circuit_switching.md` §4.4 |

**Outer tier of a hierarchy:** $\mathrm{BW}\_{\mathrm{outer}} = \min(\mathrm{BW}\_{\mathrm{nic}},\\; u \lfloor U/w \rfloor b \cdot R/N)$ for $U$ uplinks per block wired to $w$ partner blocks, $u$ of them driven per step (`06_optical_circuit_switching.md` §2.5).

**Attach or move** a block of $S$ bytes, of which a share $f$ still crosses after attaching (`06_optical_circuit_switching.md` §3.3):

$$t_{\mathrm{move}} = h\\,\alpha_{\mathrm{link}} + \frac{S}{\mathrm{BW}\_{\mathrm{path}}} \qquad t_{\mathrm{attach}} = t_{\mathrm{R}} + \alpha_{\mathrm{link}} + \frac{f\\,S}{\mathrm{BW}\_{\mathrm{circuit}}}$$

Attaching wins when $S\\,(1/\mathrm{BW}\_{\mathrm{path}} - f/\mathrm{BW}\_{\mathrm{circuit}}) > t_{\mathrm{R}} - (h-1)\\,\alpha_{\mathrm{link}}$.

**Break-even:** a rewired schedule wins while $t_{\mathrm{R}} < (t_{\mathrm{fixed}} - t_{\mathrm{rewired}}(0))/n_{\mathrm{R}}$; a one-time rewiring pays after $t_{\mathrm{R}}/(t_{\mathrm{before}} - t_{\mathrm{after}})$ collectives (`06_optical_circuit_switching.md` §3.2, §4.5).

---

## Further reading

- `01_collective_algorithms.md` — α-β model and per-primitive algorithm derivations; algbw / busbw appendix.
- `02_topology_mapping.md` — single-tier specializations (star, torus, mesh) and the per-topology cost summary (§5.1).
- `03_hierarchical_topologies.md` — multi-tier Clos / fat-tree, composition rules, NVL72 SuperPOD case study, INC at inner / outer tier.
- `04_in_network_collectives.md` — SHARP-class INC mechanics, AR-only BW-eff doubling, per-primitive ceilings, scale-up vs scale-out, and the ideal $N = 512$ ladder (§3.1).
- `05_contention_and_congestion.md` — η calibration, per-tier η on hierarchies, realistic re-run of the $N = 512$ ladder.
- `06_optical_circuit_switching.md` — circuits as links, the port split, direct exchange on a mesh, and the cost of rewiring at the job, event and step scales.
- `references.md` — primary sources for each formula and empirical value.
