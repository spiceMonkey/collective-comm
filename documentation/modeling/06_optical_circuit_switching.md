# Optical Circuit Switching: Circuits as Links, Wiring as a Choice, Rewiring as a Cost

**Author:** Yue Lu  
**Date:** December 2026  

An optical circuit switch (OCS) steers light from one fibre to another, with mirrors in the switches deployed today, and never reads a packet. The earlier notes price a switch by what it does to each message: a cut-through latency, a port bandwidth, and in `04_in_network_collectives.md` a reduction or a multicast. An OCS does none of that. Once a circuit is up it behaves like a cable between two transceivers, and the α-β form $t = n_\alpha\\,\alpha + n_\beta\\,M/\mathrm{BW}$ applies to it as to any other link. This note therefore charges an OCS for two things only: how a rank's ports are divided among its partners while the wiring is held (§2), and how long ports stay dark when the wiring changes (§3, §4). §1 describes the mechanism the two charges come from.

# Table of Contents

1. [Mechanism](#1-mechanism)
   - 1.1 [What the switch does](#11-what-the-switch-does)
   - 1.2 [Symbols and the port budget](#12-symbols-and-the-port-budget)
   - 1.3 [What can be wired](#13-what-can-be-wired)
   - 1.4 [Switch classes and the reconfiguration time](#14-switch-classes-and-the-reconfiguration-time)
2. [Fixed wiring: the switch as a topology choice](#2-fixed-wiring-the-switch-as-a-topology-choice)
   - 2.1 [The bandwidth rule](#21-the-bandwidth-rule)
   - 2.2 [Ring, torus and hypercube wirings](#22-ring-torus-and-hypercube-wirings)
   - 2.3 [Direct exchange on a mesh](#23-direct-exchange-on-a-mesh)
   - 2.4 [A job inside a larger machine](#24-a-job-inside-a-larger-machine)
   - 2.5 [The outer tier of a hierarchy](#25-the-outer-tier-of-a-hierarchy)
   - 2.6 [Worked comparison](#26-worked-comparison)
3. [Rewiring between jobs and between events](#3-rewiring-between-jobs-and-between-events)
   - 3.1 [Three time scales](#31-three-time-scales)
   - 3.2 [Job scale: amortization](#32-job-scale-amortization)
   - 3.3 [Event scale: attach or move](#33-event-scale-attach-or-move)
   - 3.4 [Regrouping and the port split](#34-regrouping-and-the-port-split)
4. [Rewiring inside a collective](#4-rewiring-inside-a-collective)
   - 4.1 [Spread, stack, overlap](#41-spread-stack-overlap)
   - 4.2 [Counting the rewirings](#42-counting-the-rewirings)
   - 4.3 [Overlapped rewiring](#43-overlapped-rewiring)
   - 4.4 [Rotating exchange](#44-rotating-exchange)
   - 4.5 [When rewiring wins](#45-when-rewiring-wins)
   - 4.6 [Worked comparison](#46-worked-comparison)
5. [What the model does not capture](#5-what-the-model-does-not-capture)
6. [Further reading](#further-reading)

---

## 1. Mechanism

### 1.1 What the switch does

Every port of the switch is a fibre. A configuration joins ports in pairs, and light entering one port of a pair leaves at the other. A rank's transceiver plugged into the switch is therefore connected to exactly one other transceiver at a time. The deployed switches have two sides and join a port on one side to a port on the other: [JUPITER-EVOLVING] says so of its switch (the caption of its Figure 6), and [TPU-V4] §7.2 describes inputs connected one-to-one to outputs. Two transceivers can be joined only if they sit on opposite sides of the same switch; §1.3 says what that leaves free.

```
   Held configuration 1              rewire               Held configuration 2

   rank A ──┐                                              rank A ──────────┐
            ├── circuit A–B        ports of the            rank B ──┐       │
   rank B ──┘                      changed pairs                    ├─ B–C  ├─ A–D
                                   are dark for t_R        rank C ──┘       │
   rank C ──┐                                              rank D ──────────┘
            ├── circuit C–D        data │ dark │ data
   rank D ──┘                           └ t_R ─┘
```

Three properties of the hardware carry the model.

1. **Transparent.** [APOLLO] describes the switch as "simply steering light from source to destination with no intermediate processing", which makes it "agnostic/transparent to bit rate, protocol, framing, line coding, and modulation formats"; [TPU-V4] says the same in one phrase, the switch "is passively reflecting light encoded at the source". There is no buffer and no per-packet decision, so a held circuit has no queueing and no contention inside the switch. A step over it costs the latency of the two endpoints plus the time of flight over the fibre, and the bytes move at the transceiver rate.
2. **One port, one partner.** [APOLLO] describes its Palomar switch as "non-blocking, 136x136" with "bijective, any-to-any input to output port connectivity". A rank with $p$ transceivers holds at most $p$ circuits. This note takes every circuit to carry data both ways between the same two transceivers, as the deployed systems do: [APOLLO] and [TPU-V4] both use circulators "to send light both ways in a fiber" ([TPU-V4]), and [JUPITER-EVOLVING] §2 names two-way circuits as the constraint its circulators bring. §5 lists the one-way variant as not modelled.
3. **Rewiring costs dark time.** Changing a pairing interrupts the ports involved. [APOLLO] reports "millisecond-scale switching time" for Palomar and states that "commercial OCS switching times are typically between 10-20ms, limited by OCS control software and mirror configuration time", adding that "receiver initialization of the optical transceiver also constrains the use of faster switching (i.e., requires burst mode operation)". The dark time $t_{\mathrm{R}}$ of this note is the whole interval during which a rewired port carries no data: controller, mirror settling and receiver lock together. Ports whose pairing does not change are assumed undisturbed.

### 1.2 Symbols and the port budget

| Symbol | Meaning |
|---|---|
| $p$ | Optical ports (transceivers) of one rank; in §2.5, the uplinks $U$ of one block of ranks |
| $b$ | Rate of one port, one direction. A circuit carries $b$ each way |
| $B = p\\,b$ | The rank's whole budget, one direction |
| $w$ | Partners a rank is wired to in one configuration |
| $k$ | Circuits per partner. In §2 the partners are given and $k = \lfloor p / w \rfloor$; in §4 $k$ is chosen and $w = \lfloor p / k \rfloor$ partners fit. Ports left over stay unused |
| $u \le w$ | Partners a step drives at the same time (§2.1) |
| $G$ | Ranks in the collective |
| $s = \lceil \log_2 G \rceil$ | Steps of a logarithmic algorithm |
| $\alpha_{\mathrm{link}}$ | Latency of one step over a held circuit: endpoint overhead plus time of flight. No switch term |
| $t_{\mathrm{R}}$ | Dark time of the ports that are rewired |
| $n_{\mathrm{R}}$ | Rewirings a schedule needs after it has started |

$M$ keeps the meaning `01_collective_algorithms.md` gives it for each primitive. $G$ is the group size, which the earlier notes write $N$ and the code calls `G`; this note keeps $N$ for all the ranks of a machine built from blocks (§2.5). $k$ and $s$ are used as defined above and not as in `00_summary.md` §1, where $k$ is a torus dimensionality and $s$ an oversubscription ratio.

**A multi-port fabric.** Each circuit has its own transceiver, so a rank can drive several partners in the same step, each at the rate of that partner's circuits, and this note charges one $\alpha_{\mathrm{link}}$ for such a step. That is the convention `02_topology_mapping.md` §3 already uses for the torus, where $\mathrm{BW}$ is per link. It differs from the full mesh of `02_topology_mapping.md` §4.1, where a rank has one port budget that it time-shares over its wires in serial slots. The two agree on bytes: with $B$ spread evenly over $G - 1$ peers, a rank still drives $B$ in total. They differ in the step count, which is where §2.3 gains.

**Both latency counts are shown.** One $\alpha_{\mathrm{link}}$ per step is right for endpoints that drive all their circuits at once; one $\alpha_{\mathrm{link}}$ per partner served is right for endpoints that start their transfers one after another. Which of the two a given machine does is a measurement this series does not have. The formulas and the code use the first. The tables of §2.2, §2.6 and §4.6 also give the second: a step in which a rank sends to $u$ partners is then charged $u\\,\alpha_{\mathrm{link}}$, and nothing else changes.

**No number in this note is a measurement.** $b$, $p$ and $\alpha_{\mathrm{link}}$ are inputs. The worked tables use $b = 100\\,\mathrm{GB/s}$ (an 800 Gb/s port, one direction) and $\alpha_{\mathrm{link}} = 2\\,\mu\mathrm{s}$ as illustration values; $2\\,\mu\mathrm{s}$ is the size `03_hierarchical_topologies.md` §1.2 uses for a NIC-to-NIC path through one switch and is not a property of any optical product.

### 1.3 What can be wired

Which pairings exist depends on how the fibres are laid out around the switches. Three layouts are documented.

- **Torus of cubes.** In [TPU-V4] the machine is built from $4 \times 4 \times 4$ blocks of chips. A block is the "electrically-cabled building block"; each face of a block has "16 links per face, totaling 96 optical links per block", and because the links of opposite faces go to the same switch, a block connects to $6 \times 16 / 2 = 48$ switches. Links "with the same dimension and index are connected to the same OCS", so what the switches can build is a torus of blocks: a slice of $4i \times 4j \times 4k$ chips, optionally with twisted wraparound links. The paper's phrase is that the switch "acts like a plugboard to skip failed units".
- **Any-to-any among ranks.** In [TOPOOPT] each server has $d$ interfaces connected to a core layer of $d$ optical switches, and the switches "connect the servers directly, forming a direct-connect topology". The prototype has 12 servers of degree four on a robotic patch panel. The job's ranks can then be joined in a wide family of degree-$d$ graphs. That paper's topology construction counts a server's transmit and receive interfaces separately, which reads as one-way circuits, the variant §5 leaves out.
- **Any-to-any among blocks.** In [JUPITER-EVOLVING] the switches sit between aggregation blocks of a datacentre fabric and replace the spine layer: a "block-level direct-connect topology that eliminates the spine switching layer". The ranks stay behind packet switches; only block-to-block capacity is circuit-switched (§2.5).

**What a two-sided switch can build.** A circuit joins a port on one side of a switch to a port on the other (§1.1). If every rank has half of its $p$ ports on each side, any wiring in which no rank holds more than $p$ circuits can be built on one switch. The circuits can always be given directions so that at most $p/2$ leave and at most $p/2$ enter each rank: join every rank that holds an odd number of circuits to one imaginary extra rank, walk the result along closed trails, and direct each circuit the way it is walked. Each circuit then runs from a port on one side at the rank it leaves to a port on the other side at the rank it enters. [JUPITER-EVOLVING] §3.1 has the matching requirement, an even number of ports from each block to each switch. With an odd $p$, or with all of a rank's ports on one side, only some wirings exist: one port per rank allows pairings between the two sides and nothing else.

The formulas of §2 take the wiring as given and assume an even $p$ split in this way. Whether a particular wiring can be built on a particular machine is a property of the layout, not of this model.

### 1.4 Switch classes and the reconfiguration time

The switching time of the device, which is a lower bound on $t_{\mathrm{R}}$ (§1.1), spans more than ten orders of magnitude across the technologies proposed for optical switching. The table repeats the comparison in [TOPOOPT] (its Table 1), which is that paper's survey and not a set of measurements made for this note. The last column is that table's cost per port: the two rows with a price are the ones the paper treats as commercially available.

| Technology | Ports | Reconfiguration | Cost per port in [TOPOOPT] |
|---|---|---|---|
| Optical patch panel (robotic) | 1008 | minutes | 100 USD |
| 3D MEMS | 384 | 10 ms | 520 USD |
| 2D MEMS | 300 | 11.5 μs | not commercial |
| RotorNet | 64 | 10 μs | not commercial |
| Silicon photonics | 256 | 900 ns | not commercial |
| Tunable lasers | 128 | 3.8 ns | not commercial |

The row labels and figures are [TOPOOPT]'s. [APOLLO]'s own comparison (its Table 1) lists a 384 × 384 switch under piezo-electric actuation and MEMS at 320 × 320, and gives the robotic panel's minutes per connection. The switches deployed in [APOLLO] and [TPU-V4] are 3D MEMS switches of 136 ports a side, with the millisecond figures of §1.1. [TOPOOPT] concludes for its own workload that "the reconfiguration latency of today's OCSs is too high for today's DNNs" when the topology is changed within a training iteration, and therefore wires each job once. §4.5 reaches the same conclusion from the cost formulas and says which collective and which payload would change it.

---

## 2. Fixed wiring: the switch as a topology choice

When the wiring is set before the job and held, the switch drops out of the cost. What remains is the choice of wiring, and one rule that turns a wiring into a bandwidth.

### 2.1 The bandwidth rule

Ports are a fixed budget. Wiring a rank to more partners gives each partner fewer circuits, and a step moves bytes at the rate of the partners it drives at that moment:

$$\mathrm{BW}\_{\mathrm{pair}} = \left\lfloor \frac{p}{w} \right\rfloor b \qquad\qquad \mathrm{BW}\_{\mathrm{step}} = u \left\lfloor \frac{p}{w} \right\rfloor b$$

where $u \le w$ is the number of partners the step drives at once. When the ports belong to a block that $n$ ranks share, each rank gets $\mathrm{BW}\_{\mathrm{step}}/n$, capped by its own NIC (§2.5).

```
   p = 8 ports per rank, G = 8 ranks

   ring                      hypercube                 mesh
   w = 2, k = 4              w = 3, k = 2              w = 7, k = 1

   0 ════ 1 ════ 2              4 ─────── 5            every rank to
   ║             ║             ╱│        ╱│            every other rank,
   7             3            0 ─────── 1 │            one circuit each
   ║             ║            │ 6 ──────┼ 7
   6 ════ 5 ════ 4            │╱        │╱
                              2 ─────── 3

   BW_pair = 4b              BW_pair = 2b              BW_pair = b
   all ports used            2 ports unused            1 port unused
```

In code this is `circuit_bw(ports, port_bw_Bps, wired, used=1, sharers=1, cap_Bps=None)`. The cost functions do not all take the same rate: the one-way ring and the torus take one neighbour's circuits (`wired` = the number of neighbours), the two-way ring the whole budget (`wired=2, used=2`), the two-way torus of $D$ dimensions both neighbours of one dimension (`wired` $= 2D$, `used=2`), and the mesh functions of §2.3 one pair (`wired` $= G - 1$, with `used` left at 1). A ring of two ranks is a single pair, `wired=1`.

### 2.2 Ring, torus and hypercube wirings

These wirings need no new cost formula. Each is an existing primitive called with the rate from §2.1.

**Ring, one way ($p \ge 2$).** A rank wires half its ports to each ring neighbour. A ring that sends one way uses only the circuits to the successor for sending, so it runs at $\lfloor p/2 \rfloor b$, half the budget: `ring_all_reduce`, `ring_all_gather` and `ring_reduce_scatter` at $\mathrm{BW} = B/2$ (for $G \ge 3$; two ranks are a single pair that holds all the ports).

**Ring, both ways.** Sending in both directions at once uses the other half. In a reduce-scatter the partial sum of shard $j$ is built along the two arcs that end at rank $j$, so no shard travels more than half-way round.

```
   Reduce-scatter of shard 3 on a two-way ring, G = 7

   0 ──► 1 ──► 2 ──► [3] ◄── 4 ◄── 5 ◄── 6        three steps, not six. In every step each
      1     2     3       3     2     1           rank forwards one shard in each direction
                                                  (the step is marked under each link)
```

Each of the $\lfloor G/2 \rfloor$ steps moves one shard of $M/G$ bytes over each direction's circuits, at $B/2$ per direction. For even $G$ the rank opposite $j$ sends half of its shard $j$ each way, so the first step moves half a shard. All-gather is the mirror image and all-reduce is the two in sequence:

$$t_{\mathrm{RS}} = t_{\mathrm{AG}} = \left\lfloor \frac{G}{2} \right\rfloor \alpha_{\mathrm{link}} + \frac{G-1}{G} \cdot \frac{M}{B} \qquad\qquad t_{\mathrm{AR}} = 2 \left\lfloor \frac{G}{2} \right\rfloor \alpha_{\mathrm{link}} + \frac{2(G-1)}{G} \cdot \frac{M}{B}$$

This is the one-way ring's BW term at the whole budget with about half its latency steps ($\lfloor G/2 \rfloor$ against $G - 1$ per pass). $\lfloor G/2 \rfloor$ is the diameter of the ring, so neither term of the reduce-scatter or the all-gather can be lowered on this wiring. The all-reduce can trade one for the other: if every rank forwards running sums of the whole vector both ways, it finishes in $\lfloor G/2 \rfloor$ steps with a BW term near $G \cdot M/B$, which is faster only for very small payloads (below about 0.8 MB at the parameters of §2.6). Here $B = 2 \lfloor p/2 \rfloor b$, which is $p\\,b$ for even $p$. In code: `two_way_ring_reduce_scatter`, `two_way_ring_all_gather` and `two_way_ring_all_reduce`, each taking the whole budget $B$.

A pipelined ring broadcast has two forms: the whole payload each way and half-way round, $\lfloor G/2 \rfloor\\,\alpha_{\mathrm{link}} + 2M/B$, or half the payload each way and all the way round, $(G-1)\\,\alpha_{\mathrm{link}} + M/B$. With $p = 1$ a rank has one partner and no ring exists for $G > 2$.

**Torus of cubes.** The formulas of `02_topology_mapping.md` §3 apply unchanged, with $\mathrm{BW}$ the rate of one torus link and the shape a multiple of the cube edge in each dimension. The switch contributes the freedom to choose the shape per job, which `02_topology_mapping.md` §3.6 already scores through $d_{\max}$. For all-reduce, all-gather and reduce-scatter those formulas run each dimension's ring one way (the all-to-all already uses both directions).

**Torus, both ways ($p \ge 2D$ for $D$ dimensions).** The two-way schedule applies to each dimension in turn. After dimension $i$ the payload is smaller by $d_i$, so the BW terms add up to $(G-1)/G$ as they do one way, now at the rate of both neighbours of one dimension, $\mathrm{BW}\_{\mathrm{dim}} = 2 \lfloor p/(2D) \rfloor b$:

$$t_{\mathrm{RS}} = t_{\mathrm{AG}} = \sum_i \left\lfloor \frac{d_i}{2} \right\rfloor \alpha_{\mathrm{link}} + \frac{G-1}{G} \cdot \frac{M}{\mathrm{BW}\_{\mathrm{dim}}} \qquad\qquad t_{\mathrm{AR}} = 2\\,t_{\mathrm{RS}}$$

```
   Reduce-scatter on a 4 × 4 torus, p = 4: one circuit per link, BW_dim = 2b

   dimension 1: every row is a two-way ring       dimension 2: every column is one
   ┌─► 0 ◄──► 1 ◄──► 2 ◄──► 3 ◄─┐                 payload M/4, 2 steps
   └────────────────────────────┘
   payload M, 2 steps                             4 steps in all; one way takes 6, at half the rate
```

That is half the BW term of the one-way torus and about half its latency steps. In code: `two_way_torus_reduce_scatter`, `two_way_torus_all_gather` and `two_way_torus_all_reduce`, each taking $\mathrm{BW}\_{\mathrm{dim}}$. The one-way functions are unchanged. The ports need not be split evenly over the dimensions: with an uneven split the cost is one two-way ring per dimension, each at its own rate (§2.6 has an example).

Only one dimension carries data at a time, so a $D$-dimensional torus still leaves $(D-1)/D$ of its circuits idle. When the dimensions have equal size, cutting the vector into $D$ parts and starting each part on a different dimension keeps them all busy: every part meets its own dimension's circuits in every phase, and the all-reduce costs $2 \sum_i \lfloor d_i/2 \rfloor\\,\alpha_{\mathrm{link}} + 2(G-1)/G \cdot M/(D\\,\mathrm{BW}\_{\mathrm{dim}})$. With every port in use that is the two-way ring's BW term with the torus's latency. The tables and the code price the one-dimension-at-a-time schedule; for dimensions of equal size, calling `two_way_torus_all_reduce` with $M/D$ gives the split one. A rank then sends to $2D$ partners in every step, so the split schedule gains less, or loses to the unsplit one at small payloads, when latency is charged per partner.

**Hypercube ($p \ge \lceil \log_2 G \rceil$).** The logarithmic algorithms of `01_collective_algorithms.md` Appendix B exchange with one partner per step, a different one at each of $s = \lceil \log_2 G \rceil$ steps. Wiring all $s$ partners at once gives each $\lfloor p/s \rfloor$ circuits, so `rabenseifner_all_reduce`, `recursive_doubling_all_gather` and `recursive_halving_reduce_scatter` run at $\mathrm{BW}\_{\mathrm{pair}} = \lfloor p/s \rfloor b$. Only one of the $s$ partner groups carries data in any step, which is the inefficiency §4 removes by rewiring. `bruck_a2a` sends to rank $i + 2^d$ and receives from rank $i - 2^d$ at step $d$; in a power-of-two group these are different partners except at the last step, so it needs $2s - 1$ partners wired (§4.2 covers other group sizes).

For all-reduce with the budget spread evenly, and $p$ a multiple of the number of partners (otherwise the rate of §2.1 applies):

| Wiring | Ports | $n_\alpha$, one per step | $n_\alpha$, one per partner (§1.2) | BW term |
|---|---|---|---|---|
| Ring, one way | $p \ge 2$, even | $2(G-1)$ | $2(G-1)$ | $\dfrac{2(G-1)}{G} \cdot \dfrac{2M}{B}$ |
| Ring, both ways ($G \ge 3$) | $p \ge 2$, even | $2 \lfloor G/2 \rfloor$ | $4 \lfloor G/2 \rfloor$ | $\dfrac{2(G-1)}{G} \cdot \dfrac{M}{B}$ |
| Torus, one way | $p \ge 2D$ | $2 \sum_i (d_i - 1)$ | $2 \sum_i (d_i - 1)$ | $\dfrac{2(G-1)}{G} \cdot \dfrac{2D\\,M}{B}$ |
| Torus, both ways ($d_i \ge 3$) | $p \ge 2D$ | $2 \sum_i \lfloor d_i/2 \rfloor$ | $4 \sum_i \lfloor d_i/2 \rfloor$ | $\dfrac{2(G-1)}{G} \cdot \dfrac{D\\,M}{B}$ |
| Hypercube | $p \ge s$, $G = 2^s$ | $2s$ | $2s$ | $\dfrac{2(G-1)}{G} \cdot \dfrac{s\\,M}{B}$ |
| Mesh (§2.3) | $p \ge G-1$ | $2$ | $2(G-1)$ | $\dfrac{2(G-1)}{G} \cdot \dfrac{M}{B}$ |

The two-way ring and the mesh have the same BW term, and no schedule in this note has a smaller one. For all-reduce, all-gather and reduce-scatter the wiring therefore buys latency steps and no bandwidth. How many steps it buys depends on the count: charged per partner, driving a ring both ways saves no latency over driving it one way, and the mesh pays as many as the one-way ring.

### 2.3 Direct exchange on a mesh

With $p \ge G - 1$ every rank holds circuits to all its peers and each collective finishes in one or two steps, because nothing waits for a port.

```
   Reduce-scatter, G = 4. Rank i holds a vector cut into shards 0..3.
   One step: every rank sends shard j to rank j, on the circuits of pair (i, j).

   rank 0 sends    shard 1 ──► rank 1        Every rank does the same at the same
   (and keeps      shard 2 ──► rank 2        moment: 12 transfers, each on its own
    shard 0)       shard 3 ──► rank 3        circuits. Rank j then adds the four
                                             shards j it holds.
```

- **Reduce-scatter.** Rank $i$ sends shard $j$ of its vector to rank $j$, for all $j \ne i$ at once. Each transfer is $M/G$ bytes over one pair.
- **All-gather.** Rank $i$ sends its own shard, $M/G$ bytes, to every peer at once.
- **All-to-all.** Rank $i$ sends chunk $j$, $M/G$ bytes, to rank $j$.

$$t = \alpha_{\mathrm{link}} + \frac{M/G}{\mathrm{BW}\_{\mathrm{pair}}}$$

- **All-reduce** is the reduce-scatter followed by the all-gather:

$$t_{\mathrm{AR}} = 2\\,\alpha_{\mathrm{link}} + 2\\,\frac{M/G}{\mathrm{BW}\_{\mathrm{pair}}} \\;\xrightarrow{\\;\mathrm{BW}\_{\mathrm{pair}} = B/(G-1)\\;}\\; 2\\,\alpha_{\mathrm{link}} + \frac{2(G-1)}{G} \cdot \frac{M}{B}$$

- **Broadcast.** The root cuts $M$ into $G$ pieces, keeps piece 0 and sends piece $j$ to peer $j$. In the second step each peer sends its piece to the other $G - 2$ peers and the root sends piece 0 to all of them. **Reduce** is the time reverse: every rank sends piece $j$ of its vector to rank $j$, the root taking piece 0; each other rank reduces what it received and sends the result to the root.

$$t_{\mathrm{BC}} = t_{\mathrm{Reduce}} = 2\\,\alpha_{\mathrm{link}} + 2\\,\frac{M/G}{\mathrm{BW}\_{\mathrm{pair}}} \qquad (G \ge 3)$$

With the budget spread evenly the BW term is $2(G-1)/G \cdot M/B$. A pipelined form cuts $M$ into $G - 1$ pieces, one per peer, and has each peer forward its piece while it is still arriving; the two steps then overlap and the cost is $2\\,\alpha_{\mathrm{link}} + (M/(G-1))/\mathrm{BW}\_{\mathrm{pair}}$, a BW term of $M/B$, the rate at which the root can emit (the pipelined limit of `01_collective_algorithms.md` Appendix C). For $G = 2$ there is one step and $t = \alpha_{\mathrm{link}} + M/\mathrm{BW}\_{\mathrm{pair}}$.

**Small payloads.** On a mesh the whole vector can also go directly in one step: root to all, all to root, or everyone to everyone, at $\alpha_{\mathrm{link}} + M/\mathrm{BW}\_{\mathrm{pair}}$. That is faster than the two-step broadcast, reduce and all-reduce above whenever $M < \alpha_{\mathrm{link}}\\,\mathrm{BW}\_{\mathrm{pair}} \cdot G/(G-2)$, about 200 kB at the parameters of §2.6. The two-step forms are the ones in the code; they are the right ones once the BW term matters.

In code: `direct_exchange_reduce_scatter`, `direct_exchange_all_gather`, `direct_exchange_a2a`, `direct_exchange_all_reduce`, `direct_exchange_broadcast` and `direct_exchange_reduce`, each taking the bandwidth of one pair.

**Relation to the full mesh of `02_topology_mapping.md` §4.1.** The BW terms agree: with $\mathrm{BW}\_{\mathrm{pair}} = B/(G-1)$ the all-to-all above costs $(G-1)/G \cdot M/B$, pairwise direct-send's term at the whole budget. The latency differs. There a rank serves its $G - 1$ wires in serial slots and pays $(G-1)\\,\alpha$; here each wire has its own transceiver and the rank pays one $\alpha_{\mathrm{link}}$. Which of the two describes a given machine depends on whether its endpoints can drive all their links at once.

**All-to-all is the collective that gains bandwidth.** On a ring or torus a chunk crosses several links on its way, so the BW term carries the relay load: $G/8$ per ring link for ring relay, $d_{\max}/8$ per torus link (`02_topology_mapping.md` §3.6). On the mesh every chunk crosses one circuit.

### 2.4 A job inside a larger machine

A job of $G_{\mathrm{job}}$ ranks on a machine of $G_{\mathrm{all}}$ ranks can be wired as a mesh of its own ranks instead of using a machine-wide mesh. Its pair rate rises from $\lfloor p/(G_{\mathrm{all}}-1) \rfloor b$ to $\lfloor p/(G_{\mathrm{job}}-1) \rfloor b$, a gain of about

$$\frac{G_{\mathrm{all}} - 1}{G_{\mathrm{job}} - 1}$$

This is the plain statement of why per-job wiring helps: the job gets the ports that a machine-wide wiring would spend on ranks outside it. On a torus of cubes the per-job freedom is the slice shape and the twist [TPU-V4]; the links per chip are fixed there, so the gain is in path length and not in circuits per partner.

### 2.5 The outer tier of a hierarchy

```
              ┌───────── circuits through the switches ─────────┐
              │        (in place of a spine layer)               │
         ┌────┴─────┐        ┌──────────┐        ┌──────────┐   │
         │ packet   ├────────┤ packet   ├────────┤ packet   ├───┘
         │ switch   │        │ switch   │        │ switch   │
         │ ■ ■ ■ ■  │        │ ■ ■ ■ ■  │        │ ■ ■ ■ ■  │      R blocks, N/R ranks each,
         └──────────┘        └──────────┘        └──────────┘      U uplinks of rate b per block
```

When the ranks sit behind packet switches and only the blocks are joined by circuits, the composition of `03_hierarchical_topologies.md` §2.1 stays as it is: inner reduce-scatter, outer all-reduce on the reduced payload $M R / N$, inner all-gather. A rank still has one NIC. What changes is the outer bandwidth. In an outer step all $N/R$ ranks of a block cross to the same partner block, so they share the circuits of that block pair:

$$\mathrm{BW}\_{\mathrm{outer}} = \min\left( \mathrm{BW}\_{\mathrm{nic}},\\; \frac{u \lfloor U / w \rfloor b}{N/R} \right)$$

with $U$ the block's uplinks, $w$ the partner blocks it is wired to and $u$ the number the step drives. $\alpha_{\mathrm{outer}}$ is the latency of a path through the two blocks' own switches, with no spine traversal.

Two pairings of wiring and schedule use the uplinks fully (for even $U$, and for $U$ a multiple of $R - 1$):

- **Blocks wired as a ring, outer ring both ways:** $w = u = 2$, so $\mathrm{BW}\_{\mathrm{outer}} = \min(\mathrm{BW}\_{\mathrm{nic}},\\; U b\\,R/N)$, and the outer phase is `two_way_ring_all_reduce` with that rate as the budget.
- **Uniform block mesh, direct exchange between blocks:** $w = u = R - 1$. A rank exchanges with its $R - 1$ counterparts in one step through its one NIC, so each pair gets $\mathrm{BW}\_{\mathrm{outer}}/(R-1)$, and the outer phase is `direct_exchange_all_reduce` at that pair rate.

In both pairings a rank addresses several partner blocks in one step through one NIC. The costs above charge one $\alpha_{\mathrm{outer}}$ for such a step, the convention of the two-tree rows in `00_summary.md` §4. Under the other convention of this series, one $\alpha$ for each partner served (`02_topology_mapping.md` §4.1), the direct exchange costs $2(R-1)\\,\alpha_{\mathrm{outer}}$ and the two-way ring $4 \lfloor R/2 \rfloor\\,\alpha_{\mathrm{outer}}$, with the same BW terms as long as the ranks of a block stagger the partner blocks they serve, so that all the uplinks stay busy (for $R \ge 3$; with two blocks a rank has one partner). The latency advantage of the block mesh is therefore a statement about endpoints that serve their partners concurrently and not a property of the wiring.

A ring schedule on a uniform block mesh is the mismatch to avoid: it drives two of the $R - 1$ pair groups and leaves the rest of the uplinks idle. [JUPITER-EVOLVING] began with "a uniform mesh" for blocks of equal speed and radix, in which "every block pair has equal (within one) number of direct logical links", and now fits the block-to-block link counts to the traffic. Across its fleet, with traffic and topology engineering together, it reports 60% of traffic on the direct block-to-block path and the rest transiting one more block. This note prices direct paths only (§5).

### 2.6 Worked comparison

$G = 64$, $p = 8$ ports of $b = 100\\,\mathrm{GB/s}$ ($B = 800\\,\mathrm{GB/s}$), $\alpha_{\mathrm{link}} = 2\\,\mu\mathrm{s}$; illustration values (§1.2).

| Collective | Wiring | Call | 16 MB, α per step | 1 GB, α per step | 16 MB, α per partner | 1 GB, α per partner |
|---|---|---|---|---|---|---|
| AR | Ring, both ways | `two_way_ring_all_reduce` at $8b$ | 167.4 μs | 2.59 ms | 295.4 μs | 2.72 ms |
| AR | Ring, one way | `ring_all_reduce` at $4b$ | 330.8 μs | 5.17 ms | 330.8 μs | 5.17 ms |
| AR | Torus $8 \times 8$, both ways, 2 circuits per link | `two_way_torus_all_reduce` at $4b$ | 110.8 μs | 4.95 ms | 142.8 μs | 4.99 ms |
| AR | Torus $8 \times 8$, one way | `torus_all_reduce` at $2b$ | 213.5 μs | 9.90 ms | 213.5 μs | 9.90 ms |
| AR | Torus $4 \times 4 \times 4$, both ways | `two_way_torus_all_reduce` at $2b$ | 181.5 μs | 9.87 ms | 205.5 μs | 9.89 ms |
| AR | Torus $4 \times 4 \times 4$, one way | `torus_all_reduce` at $b$ | 351.0 μs | 19.72 ms | 351.0 μs | 19.72 ms |
| AR | Hypercube, 6 partners | `rabenseifner_all_reduce` at $b$ | 339.0 μs | 19.71 ms | 339.0 μs | 19.71 ms |
| AR | Mesh (63 circuits per rank) | `direct_exchange_all_reduce` at $b$ | 9.0 μs | 316.5 μs | 257.0 μs | 564.5 μs |
| A2A | Ring relay, both directions | `ring_relay_a2a` at $4b$ | 384.0 μs | 20.06 ms | 448.0 μs | 20.13 ms |
| A2A | Torus $4 \times 4 \times 4$ | `torus_a2a` at $b$ | 92.0 μs | 5.01 ms | 152.0 μs | 5.07 ms |
| A2A | Mesh (63 circuits per rank) | `direct_exchange_a2a` at $b$ | 4.5 μs | 158.2 μs | 128.5 μs | 282.2 μs |

The functions return the "per step" columns. The "per partner" columns add $(u-1)\\,\alpha_{\mathrm{link}}$ for every step in which a rank sends to $u$ partners (§1.2): two on a ring or a torus dimension driven both ways, 63 on the mesh, and six in the torus all-to-all, where that is an upper bound because not every link is busy in every step.

On eight ports the fastest all-reduce of the table depends on the payload. At 16 MB it is the $8 \times 8$ torus driven both ways, which needs a quarter of the ring's latency steps. At 1 GB it is the two-way ring, which moves the fewest bytes per unit of budget; with one $\alpha_{\mathrm{link}}$ per step the two cross at about 39 MB. The hypercube and the $4 \times 4 \times 4$ torus hold fewer circuits per partner and leave two of the eight ports unused. The mesh is the row the latency count changes most, from 9 μs to 257 μs at 16 MB.

The table is not a search over wirings or schedules. The even port split is not the best one for a product of two rings reduced one dimension at a time: with six ports on the dimension reduced first and two on the other, the $8 \times 8$ torus costs $16\\,\alpha_{\mathrm{link}} + 0.40\\,M/b$, which is 96 μs at 16 MB and 4.04 ms at 1 GB, and beats the flat ring below about 62 MB. With the vector split over both dimensions at once (§2.2) the evenly wired torus costs 71.4 μs and 2.49 ms and beats the flat ring at every payload (with one $\alpha_{\mathrm{link}}$ per partner, 167.4 μs and 2.59 ms, which still beats the ring). Other products also beat the ring, for instance two meshes of four and a ring of four ($3 + 3 + 2$ ports) at 124 μs. §4.5 returns to this. The mesh rows are a different machine, with 63 circuits per rank (64 ports under the even split of §1.3, one of them dark) and about eight times the budget. For all-to-all the order reverses: the torus beats the ring because its chunks cross fewer links.

---

## 3. Rewiring between jobs and between events

### 3.1 Three time scales

A rewiring always costs $n_{\mathrm{R}}\\,t_{\mathrm{R}}$. Whether that is small depends on what it is compared with.

| Scale | Rewire between | Compared with | Section |
|---|---|---|---|
| Job | jobs, or phases of one job | the collectives that follow | §3.2 |
| Event | accesses to a large block of state | moving that block | §3.3 |
| Step | steps of one collective | one step | §4 |

### 3.2 Job scale: amortization

If the present wiring gives a collective the cost $t_{\mathrm{before}}$ and another wiring gives it $t_{\mathrm{after}}$, changing the wiring once pays for itself after

$$n^{\star} = \frac{t_{\mathrm{R}}}{t_{\mathrm{before}} - t_{\mathrm{after}}}$$

collectives. This is the fixed-wiring case of §2 with a one-time charge. At $t_{\mathrm{R}} = 10\\,\mathrm{ms}$ and a saving of $100\\,\mu\mathrm{s}$ per collective it is 100 collectives; with a robotic patch panel at minutes it is on the order of a million, and [APOLLO] notes that such a panel moves one connection at a time. During $t_{\mathrm{R}}$ the rewired ports carry nothing, so a collective that needs them waits; the formula counts that wait once.

### 3.3 Event scale: attach or move

A rank needs a block of $S$ bytes that another rank or a memory node holds. It can pull the bytes over the links that exist, or point a circuit at the holder and leave them there.

```
   Move the bytes                              Move the circuit

   A ════ X ════ B                             A ┄┄┄┄ X      B        A–X released
   ◄──── S bytes over h = 2 links ──── [S]     ╚═════════════╝        A–B up after t_R
                                                             [S]      only f·S crosses
```

$$t_{\mathrm{move}} = h\\,\alpha_{\mathrm{link}} + \frac{S}{\mathrm{BW}\_{\mathrm{path}}} \qquad\qquad t_{\mathrm{attach}} = t_{\mathrm{R}} + \alpha_{\mathrm{link}} + \frac{f\\,S}{\mathrm{BW}\_{\mathrm{circuit}}}$$

$h$ is the number of links on the existing path and $\mathrm{BW}\_{\mathrm{path}}$ the rate the transfer gets on its slowest link, with intermediate ranks forwarding as bytes arrive. $\mathrm{BW}\_{\mathrm{circuit}}$ is the rate of the new circuits, and $f \in [0, 1]$ is the share of the block that still crosses after attaching. Attaching wins when

$$S \left( \frac{1}{\mathrm{BW}\_{\mathrm{path}}} - \frac{f}{\mathrm{BW}\_{\mathrm{circuit}}} \right) > t_{\mathrm{R}} - (h-1)\\,\alpha_{\mathrm{link}}$$

Two cases frame it.

- **Used in place, $f = 0$.** The holder serves the block where it lies, and attaching wins above $S^{\star} \approx t_{\mathrm{R}}\\,\mathrm{BW}\_{\mathrm{path}}$. At $t_{\mathrm{R}} = 10\\,\mathrm{ms}$ and $\mathrm{BW}\_{\mathrm{path}} = 100\\,\mathrm{GB/s}$ that is 1 GB. Reaching a block of which only a part has to cross ($f < 1$) is the one regime of this note where a single rewiring by a millisecond switch pays for itself within one operation.
- **Read in full, $f = 1$.** The bytes cross either way, so attaching gains on bytes only if the new circuit is faster than the existing path. If it is not, the left side is zero or negative and no large block favours attaching. What remains is the latency of the links saved: when $t_{\mathrm{R}} < (h-1)\\,\alpha_{\mathrm{link}}$ the right side is negative as well, and attaching wins for every block on an equally fast circuit, or for blocks smaller than $\left( (h-1)\\,\alpha_{\mathrm{link}} - t_{\mathrm{R}} \right) / \left( f/\mathrm{BW}\_{\mathrm{circuit}} - 1/\mathrm{BW}\_{\mathrm{path}} \right)$ on a slower one. That corner needs a path of at least two links and a switch faster than their latency.

**Example: swapping a block of a memory pool.** Ranks keep large blocks in pools of memory that several of them can reach. A rank is done with one block and needs another. Either the rank copies the block it works on into its own memory, which has room for one, and the pool keeps no second copy; or the blocks stay in the pools and the rank reaches the current one over a circuit.

```
   Swap by copy                                 Swap by circuit

   rank ──── S out ────► pool A                 rank ┄┄┄┄ pool A     released, block stays there
   rank ◄─── S in ────── pool B                 rank ════ pool B     up after t_R
   2S bytes over the links                      only f·S bytes cross
```

By copy the old block is written out and then the new one is read in. By circuit the rank's ports are pointed from one block to the other:

$$t_{\mathrm{copy}} = 2 \left( h\\,\alpha_{\mathrm{link}} + \frac{S}{\mathrm{BW}\_{\mathrm{path}}} \right) \qquad\qquad t_{\mathrm{circuit}} = t_{\mathrm{R}} + \alpha_{\mathrm{link}} + \frac{f\\,S}{\mathrm{BW}\_{\mathrm{circuit}}}$$

With $S = 8\\,\mathrm{GB}$, $h = 1$, 100 GB/s on both paths and $t_{\mathrm{R}} = 10\\,\mathrm{ms}$, the copy takes 160 ms and the circuit 30 ms if a quarter of the new block is read. At equal rates and $h = 1$ the circuit wins above $S = (t_{\mathrm{R}} - \alpha_{\mathrm{link}})\\,\mathrm{BW}/(2 - f)$: about 0.5 GB when nothing of the new block has to cross, and about 0.57 GB at a quarter.

The factor of two is the write-out, so the result rests on it. If the pool does keep a copy and the old block was not changed, the rank drops it and only reads: the copy takes 80 ms in this example, and the comparison is the one above for a single block, where a block read in full never favours the circuit at equal rates. The same holds if the copy can send and receive at the same time. In the circuit case, bytes the rank changed also have to cross to pool A, and their time is added to $t_{\mathrm{circuit}}$. The model prices bulk transfers, not the latency of single loads and stores to a block used in place. In code the copy is two `p2p_hop` calls and the circuit is `attach_time`; the block sizes are illustration values, as everywhere in this note.

In code: `attach_time`, and `attach_win_range_bytes`, which returns the range of block sizes for which attaching is the faster of the two (empty when it never is). `attach_break_even_bytes` is the lower end of that range: $S^{\star}$ in the usual case, zero when attaching already wins for an empty block, infinity when it never wins. The move is `p2p_hop` for $h = 1$.

### 3.4 Regrouping and the port split

Changing which ranks form a group is the same event with a different payload. It costs one $t_{\mathrm{R}}$, plus the move of whatever state the new member does not yet hold, and is repaid over the collectives that follow by §3.2.

Ports pointed at a holder of state outside the group, a pool of memory nodes for instance, are ports taken from the group's own wiring. With $p = p_{\mathrm{group}} + p_{\mathrm{pool}}$, the group's collectives run on $p_{\mathrm{group}}$ in the formulas of §2 and the pool is reached at $p_{\mathrm{pool}}\\,b$. Choosing the split, and deciding how often an attach happens, belongs to whatever uses this model; the swap of §3.3 is an example of the arithmetic and not a claim about a workload.

---

## 4. Rewiring inside a collective

### 4.1 Spread, stack, overlap

A logarithmic algorithm needs a different partner at each of its $s$ steps. The same $p$ ports can serve it three ways.

```
   Four steps with doubling payloads. ░ = dark.

   Spread    every partner wired, p/4 ports each, no rewiring
             │ step 1 │   step 2   │       step 3       │            step 4            │

   Stack     all p ports on the current partner, rewire between steps
             │1│░░░│ 2 │░░░│  3  │░░░│    4    │

   Overlap   two groups of p/2 ports; one rewires while the other works
     group a │ 1 │░░░│ │    3    │
     group b     │  2  │░░░│     │         4         │
             (a step starts when the one before it has finished; only a
              rewiring runs alongside a step)
```

- **Spread** is the hypercube wiring of §2.2: no rewiring, every step at $\lfloor p/s \rfloor b$.
- **Stack** puts $k$ circuits on each partner and holds $w = \lfloor p/k \rfloor$ partners at a time. Every step runs at $k\\,b$, and the wiring changes whenever the next partner is not among the $w$ held. Waiting for every change gives

$$t = t_{\mathrm{alg}}(\alpha_{\mathrm{link}},\\; \mathrm{BW} = k\\,b) + n_{\mathrm{R}}\\,t_{\mathrm{R}}$$

where $t_{\mathrm{alg}}$ is the existing closed form. With $k = p$ every step uses the whole budget.
- **Overlap** is stacking with $w \ge 2$ in which a port group starts rewiring as soon as its partner is no longer needed, while the other groups carry data (§4.3). Bruck needs $w \ge 4$ for this, because each of its steps occupies two groups.

In code: `rewired_cost(algorithm, M, G, alpha_s, bw_Bps, ports, t_reconf_s, circuits_per_partner, preconfigured, overlap)`.

### 4.2 Counting the rewirings

A configuration holds $w$ partners. The steps need their partners in a fixed order, so the fewest configurations is found by letting each one cover as many consecutive steps as fit; $n_{\mathrm{R}}$ is that count, less one if the first configuration is set before the collective starts.

- **Recursive-doubling all-gather, recursive-halving reduce-scatter.** $s$ distinct partners, one per step: $\lceil s/w \rceil$ configurations,

$$n_{\mathrm{R}} = \left\lceil \frac{s}{w} \right\rceil - 1$$

- **Rabenseifner all-reduce.** The halving pass uses the partners at distances $1, 2, \dots, G/2$ and the doubling pass revisits them in the reverse order (`01_collective_algorithms.md` Appendix B.2). The configuration held at the turn serves the end of the first pass and the start of the second, so

$$n_{\mathrm{R}} = 2 \left( \left\lceil \frac{s}{w} \right\rceil - 1 \right)$$

- **Bruck all-to-all.** Each step needs two partners held at once, the rank it sends to and the rank it receives from, so $w \ge 2$ is required. For even $w$ and a power-of-two group the count is $\lceil (2s-1)/w \rceil$ configurations. In a group that is not a power of two some of these partners coincide (rank $i + 2^d$ is rank $i - 2^e$ whenever $2^d + 2^e$ is a multiple of $G$), and the count can be lower.

In code: `reconfigurations_needed`, which counts by covering the step sequence and so also handles the cases without a tidy closed form.

### 4.3 Overlapped rewiring

Let step $i$ take $\tau_i = \alpha_{\mathrm{link}} + m_i/(k\\,b)$, with $m_i$ the bytes a rank sends in that step. A step can start when the previous step has finished and its own circuits are up, which is $t_{\mathrm{R}}$ after their ports were released:

$$\mathrm{start}\_i = \max\left( \mathrm{finish}\_{i-1},\\; \mathrm{ready}\_i \right) \qquad \mathrm{finish}\_i = \mathrm{start}\_i + \tau_i$$

For a one-pass algorithm with one partner per step and window $w$, the ports that served step $i - w$ are the ones rewired for step $i$, so $\mathrm{ready}\_i = \mathrm{finish}\_{i-w} + t_{\mathrm{R}}$ for $i > w$ (steps numbered from 1) and zero before that. Three consequences follow.

- With $w = 1$ nothing overlaps: $\mathrm{ready}\_i = \mathrm{finish}\_{i-1} + t_{\mathrm{R}}$, the waiting form of §4.1.
- With $w \ge 2$ a port group rewires alongside the $w - 1$ steps between its release and its next use, and the rewiring is completely hidden when $t_{\mathrm{R}}$ is no longer than each of those runs. A sufficient test is the shortest run of $w - 1$ consecutive steps. The cost is then the $t_{\mathrm{R}} = 0$ cost at rate $k\\,b$.
- Bruck occupies two port groups in each step, so a window of $w$ holds $\lfloor w/2 \rfloor$ steps and nothing is hidden below $w = 4$.

Overlap therefore trades rate for hidden rewiring: holding $w$ partners divides the stacked rate by $w$. The per-step payloads are $M/G, 2M/G, \dots, M/2$ for recursive doubling, the reverse for recursive halving, both in turn for Rabenseifner, and $M/2$ per step for Bruck (the same bound `bruck_a2a` uses). They are exact for power-of-two groups, to which `rewired_cost(..., overlap=True)` is restricted.

### 4.4 Rotating exchange

The mesh of §2.3 needs $G - 1$ ports. With fewer, the direct exchange runs in rounds: hold circuits to $p$ peers, exchange one shard with each, rewire to the next $p$.

```
   G = 6, p = 1: five rounds, each a perfect matching (a round-robin tournament)

   round 1   0–5  1–4  2–3          round 4   0–2  3–1  4–5
   round 2   0–4  5–3  1–2          round 5   0–1  2–5  3–4
   round 3   0–3  4–2  5–1          four rewirings between the five rounds
```

Every rank must meet $G - 1$ peers at $p$ per round, so at least $\lceil (G-1)/p \rceil$ rounds are needed. That number is reached when $G$ or $p$ is even: the pairs of an even group split into $G - 1$ perfect matchings, and those of an odd group into $(G-1)/2$ rings. When both are odd one rank sits out of each matching, and $\lceil G/p \rceil$ rounds are needed and suffice.

$$n_{\mathrm{c}} = \left\lceil \frac{G-1}{p} \right\rceil \quad \left( \left\lceil \frac{G}{p} \right\rceil \text{ when } G \text{ and } p \text{ are both odd} \right)$$

All but one of the rounds are full: $p$ peers, one circuit each. The remaining round holds the $r$ peers left over and stacks its spare ports, $c$ circuits on each pair:

$$r = (G - 1) - (n_{\mathrm{c}} - 1)\\,p \quad \left( G - (n_{\mathrm{c}} - 1)\\,p \text{ when } G \text{ and } p \text{ are both odd and } n_{\mathrm{c}} \ge 2 \right), \qquad c = \left\lfloor \frac{p}{r} \right\rfloor$$

In the odd case the rounds are made of the $G$ matchings that each leave one rank out, so $r$ counts matchings: a rank that sits out of one has one peer fewer and one idle port in that round, full or short. With a single round ($p \ge G - 1$) there is nothing to sit out of and $r = G - 1$ whatever the parity.

$$t = (n_{\mathrm{c}} - 1) \left( \alpha_{\mathrm{link}} + \frac{M/G}{b} \right) + \alpha_{\mathrm{link}} + \frac{M/G}{c\\,b} + (n_{\mathrm{c}} - 1)\\,t_{\mathrm{R}}$$

```
   G = 6, p = 4: two rounds (the five matchings drawn above, four and one)

   round 1   four peers, one circuit each      matchings 1 to 4       α + (M/6)/b
   round 2   the last peer on all four ports   matching 5, c = 4      α + (M/6)/(4b)
```

That is reduce-scatter, all-gather or all-to-all. All-reduce costs twice as much: its all-gather pass replays the rounds in reverse order, so the turn needs no rewiring. The BW term is $(n_{\mathrm{c}} - 1 + 1/c)\\,p/G \cdot M/B$. When $r$ divides $p$, and $G$ or $p$ is even, no port idles and this is $(G-1)/G \cdot M/B$, the mesh's; otherwise some ports idle and it is larger. In the worked case of §4.6 seven peers are left for eight ports, so $c = 1$ and one port idles in the last round. With $p \ge G - 1$ the only round is the short one and the result is the mesh of §2.3. The plan uses the fewest rounds; plans with more rounds, which buy circuits per pair with rewirings, are not considered. The rounds are synchronized, so no port can be rewired ahead of its partner's and there is nothing to overlap.

The round counts are those of a switch that can join any two ranks. On a two-sided switch (§1.3) the rounds with an odd $p$ cannot always be built; the single-port schedule drawn above needs every rank to reach both sides, for instance with two ports of which one is lit in each round.

In code: `exchange_rounds(G, ports)` and `rotating_exchange(M, G, alpha_s, bw_Bps, ports, t_reconf_s, passes, preconfigured)`.

### 4.5 When rewiring wins

A rewired schedule beats a fixed wiring while

$$t_{\mathrm{R}} < t_{\mathrm{R}}^{\star} = \frac{t_{\mathrm{fixed}} - t_{\mathrm{rewired}}(t_{\mathrm{R}} = 0)}{n_{\mathrm{R}}}$$

(`reconfiguration_break_even`). What the numerator contains depends on the collective.

**All-reduce, all-gather, reduce-scatter.** The reference is the two-way ring, which runs at the whole budget and has the smallest BW term (§2.2). A stacked schedule with $k = p$ has the same BW term, so the numerator holds latency steps only. For stacked Rabenseifner (power-of-two $G$):

$$t_{\mathrm{R}}^{\star} = \frac{G\\,\alpha_{\mathrm{link}} - 2s\\,\alpha_{\mathrm{link}}}{2(s-1)} = \frac{G/2 - s}{s - 1}\\,\alpha_{\mathrm{link}}$$

This does not depend on the payload. It is $5.2\\,\alpha_{\mathrm{link}}$ at $G = 64$ and grows with the group roughly as $G / (2 \log_2 G)$, to about $56\\,\alpha_{\mathrm{link}}$ at $G = 1024$; but at that size the flat ring is itself slow in latency steps, and a fixed wiring of smaller diameter narrows the margin (§2.6): against the two-way $8 \times 8$ torus at $G = 64$ it is 4.7 μs at 16 MB in place of 10.4 μs, and against the same torus with the vector split over both dimensions (§2.2) it is $0.4\\,\alpha_{\mathrm{link}}$ at any payload. The two-way ring is the reference of this section because it exists for every group size, not because it is the hardest one to beat. For the rotating exchange the margin is about $(p/2 - 1)\\,\alpha_{\mathrm{link}}$ when no port idles (§4.4). When some do, the idle ports cost bandwidth, the margin falls as the payload grows, and above some payload (about 2.5 GB in the worked case of §4.6) the rotating all-reduce loses to the ring even with instant rewiring. Rewiring inside these collectives therefore needs a switch whose dark time is a few link latencies to beat the ring, and less than one to beat the split torus.

**All-to-all.** Fixed wirings on few ports relay, and the rotating exchange does not, so the numerator holds bandwidth:

$$t_{\mathrm{R}}^{\star} \approx \frac{(c_{\mathrm{fixed}} - 1)\\,M/B}{n_{\mathrm{c}} - 1} \approx (c_{\mathrm{fixed}} - 1)\\,\frac{M/G}{b}$$

where $c_{\mathrm{fixed}}\\,M/B$ is the fixed wiring's BW term (for the worked torus below, $c_{\mathrm{fixed}} = 4$). The dark time must stay below a few times $(M/G)/b$, the time to send one pair's chunk over one circuit. At $b = 100\\,\mathrm{GB/s}$ a 10 ms switch needs chunks of several hundred megabytes per pair; a 10 μs switch needs several hundred kilobytes.

**Against the spread wiring.** If the fixed alternative is the hypercube (for instance because the schedule is logarithmic for other reasons), stacking also gains bandwidth: the rate rises from $\lfloor p/s \rfloor b$ to $p\\,b$, and $t_{\mathrm{R}}^{\star}$ grows with $M$.

### 4.6 Worked comparison

Same parameters as §2.6: $G = 64$, $p = 8$, $b = 100\\,\mathrm{GB/s}$, $\alpha_{\mathrm{link}} = 2\\,\mu\mathrm{s}$, first configuration set beforehand.

| Schedule | $n_{\mathrm{R}}$ | $t_{\mathrm{R}} = 0$ | $1\\,\mu\mathrm{s}$ | $10\\,\mu\mathrm{s}$ | $10\\,\mathrm{ms}$ | α per partner adds |
|---|---|---|---|---|---|---|
| **AR, $M = 16\\,\mathrm{MB}$** — fixed ring, both ways | 0 | 167.4 μs | 167.4 μs | 167.4 μs | 167.4 μs | 128 μs |
| Fixed torus $8 \times 8$, both ways | 0 | 110.8 μs | 110.8 μs | 110.8 μs | 110.8 μs | 32 μs |
| Stacked Rabenseifner, $k = 8$ | 10 | 63.4 μs | 73.4 μs | 163.4 μs | 100.06 ms | 0 |
| Rabenseifner, $k = 4$, waiting | 4 | 102.8 μs | 106.8 μs | 142.8 μs | 40.10 ms | 0 |
| Rabenseifner, $k = 4$, overlapped | (4) | 102.8 μs | 102.8 μs | 122.2 μs | 40.08 ms | 0 |
| Rotating exchange, two passes | 14 | 72.0 μs | 86.0 μs | 212.0 μs | 140.07 ms | 220 μs |
| **A2A, $M = 16\\,\mathrm{MB}$** — fixed torus $4 \times 4 \times 4$ | 0 | 92.0 μs | 92.0 μs | 92.0 μs | 92.0 μs | up to 60 μs |
| Rotating exchange | 7 | 36.0 μs | 43.0 μs | 106.0 μs | 70.04 ms | 110 μs |
| **A2A, $M = 1\\,\mathrm{GB}$** — fixed torus $4 \times 4 \times 4$ | 0 | 5.01 ms | 5.01 ms | 5.01 ms | 5.01 ms | up to 60 μs |
| Rotating exchange | 7 | 1.27 ms | 1.27 ms | 1.34 ms | 71.27 ms | 110 μs |

The break-even dark times are 10.4 μs for stacked Rabenseifner against the two-way ring (at any payload), 6.8 μs for the rotating all-reduce at 16 MB (4.1 μs at 1 GB), and for the rotating all-to-all against the torus 8.0 μs at 16 MB and 535 μs at 1 GB. Against the two-way $8 \times 8$ torus the first figure falls to 4.7 μs at 16 MB, and against the uneven product of two rings in §2.6 to 3.3 μs. With a 10 ms switch every rewired row loses; with a 1 μs switch and one $\alpha_{\mathrm{link}}$ per step, every rewired row beats the fixed rows of this table. The split $8 \times 8$ torus of §2.2, at 71.4 μs, is not in the table and still beats every rewired all-reduce at 1 μs.

The last column is the same at every $t_{\mathrm{R}}$. Charged per partner, the rotating exchange loses most of its advantage at 16 MB, since a rank still serves 63 peers: its break-even falls to 0.2 μs for the all-reduce against the ring and to at most 0.9 μs for the all-to-all, while at 1 GB the all-to-all hardly moves (528 μs). Against the $8 \times 8$ torus the rotating all-reduce then loses even with instant rewiring (292 μs against 142.8 μs). Stacked Rabenseifner serves one partner per step and pays nothing more, so its break-even rises to 23.2 μs against the ring and 7.9 μs against the $8 \times 8$ torus.

The rewiring count in brackets is that of the waiting form; the overlapped schedule rewires one port group at a time. Its cost is not linear in $t_{\mathrm{R}}$, so the formula of §4.5 does not give its break-even: evaluated directly, the overlapped row crosses the two-way ring at 21.3 μs, where the waiting form with the same $k$ crosses at 16.2 μs. The overlapped row shows §4.3: at 1 μs the rewiring is hidden completely, at 10 ms almost none of it is.

![Cost of fixed and rewired schedules against the reconfiguration time](assets/charts/ocs_cost_vs_reconfiguration_time.svg)

*Figure: cost against $t_{\mathrm{R}}$ at the parameters above, for all-reduce at 16 MB and all-to-all at 16 MB and 1 GB. Fixed wirings are horizontal lines; a rewired schedule wins to the left of where it crosses the fixed line of the same collective and payload. The vertical marks are switching times from §1.4; the patch panel lies beyond the axis.*

![Block size above which attaching beats moving](assets/charts/ocs_attach_break_even.svg)

*Figure: the break-even block size $S^{\star}$ of §3.3 against $t_{\mathrm{R}}$ when the new circuit is no faster than the existing path (both 100 GB/s): a block used in place, and blocks of which a growing share $f$ is read. On a path of one link $S^{\star} = t_{\mathrm{R}}\\,\mathrm{BW}/(1-f)$, so the lines move up as $f$ approaches 1 and a block read in full never favours attaching.*

### 4.7 One cost, two cases: the calculators

Every schedule in this chapter has one cost,

$$t = t_{\mathrm{wiring}} + n_{\mathrm{R}}\\,t_{\mathrm{R}}$$

where $t_{\mathrm{wiring}}$ is the cost of the steps on the circuits in place and $n_{\mathrm{R}}$ counts the rewirings on the critical path. Fixed wiring is the case $n_{\mathrm{R}} = 0$, so each rewiring calculator returns the fixed-wiring result when nothing has to be rewired, whatever $t_{\mathrm{R}}$ it is given (with the first wiring in place, which is the default; `preconfigured=False` charges one $t_{\mathrm{R}}$ for it):

| Rewiring calculator | When | It returns |
|---|---|---|
| `rewired_cost` | the ports hold every partner the algorithm uses | the logarithmic function at $k\\,b$: the hypercube wiring of §2.2 |
| `rotating_exchange` | $p \ge G - 1$ | `direct_exchange_*` at $\lfloor p/(G-1) \rfloor\\,b$: the mesh of §2.3 |
| `attach_time` | $t_{\mathrm{R}} = 0$ and $f = 1$ | `p2p_hop` over the circuit |

A ring or a torus keeps the same partners at every step. It has nothing to rewire, so it has a fixed form only. The converse does not hold: a fixed-wiring function cannot price a schedule whose partners do not all fit in the ports.

| Function | What it returns | Section |
|---|---|---|
| **Fixed wiring** ($n_{\mathrm{R}} = 0$) | | |
| `circuit_bw` | the rate one participant gets: ports, partners wired, partners driven, sharers, NIC cap | §2.1, §2.5 |
| `two_way_ring_reduce_scatter`, `two_way_ring_all_gather`, `two_way_ring_all_reduce` | a ring driven both ways, given the whole budget $B$ | §2.2 |
| `two_way_torus_reduce_scatter`, `two_way_torus_all_gather`, `two_way_torus_all_reduce` | a torus with every dimension driven both ways, one dimension at a time, given one dimension's budget | §2.2 |
| the ring, torus and logarithmic functions of `01_collective_algorithms.md` and `02_topology_mapping.md` | one-way ring, torus and hypercube wirings, at the rate from `circuit_bw` | §2.2 |
| `direct_exchange_*` (six collectives) | one-step and two-step collectives on a mesh, given the pair rate | §2.3 |
| **Rewiring** | | |
| `attach_time`, `attach_win_range_bytes`, `attach_break_even_bytes` | reaching a block by moving a circuit; the block sizes for which that beats moving the bytes | §3.3 |
| `reconfigurations_needed` | $n_{\mathrm{R}}$ for the four logarithmic algorithms | §4.2 |
| `rewired_cost` | a logarithmic algorithm on stacked circuits, waiting or overlapped | §4.1, §4.3 |
| `exchange_rounds`, `rotating_exchange` | rounds and cost of the direct exchange with fewer ports than peers | §4.4 |
| `reconfiguration_break_even` | the largest $t_{\mathrm{R}}$ at which a rewired schedule still beats a fixed one | §4.5 |

The job-scale payback of §3.2 is one division of $t_{\mathrm{R}}$ by the difference of two of these results and has no function of its own. `05_circuit_switching.ipynb` works through the fixed wirings, the rewired schedules, the break-evens and the attach-or-move comparison at the worked parameters, and `test_coefficients.py` asserts the three reductions above.

---

## 5. What the model does not capture

1. **The optical link budget.** Each pass through a switch costs optical power ([APOLLO] gives a worst-case insertion loss of 2 dB for Palomar), which bounds how many switches a path may cross and which transceivers work. The model assumes a circuit that is up runs at the full port rate.
2. **The controller.** Computing a wiring and synchronizing it with the schedule is inside $t_{\mathrm{R}}$ and otherwise free. A schedule that rewires between steps needs the controller to know the collective's step boundaries.
3. **Disturbance of other ports.** Ports whose pairing does not change are assumed to keep working during a rewiring. If a switch interrupts all ports, every rewiring is a full stop and the overlapped form of §4.3 does not apply.
4. **Transit paths.** Traffic that crosses an intermediate rank or block appears only where an existing relay formula is used (`ring_relay_a2a`, `torus_a2a`, the path of §3.3). Block fabrics do route part of their traffic through a third block ([JUPITER-EVOLVING], §2.5).
5. **One-way circuits.** A switch can pair a rank's transmitter with one partner and its receiver with another, which would let a one-direction ring use every port. The model takes every circuit as a two-way link between two transceivers, the constraint [JUPITER-EVOLVING] accepts with its circulators.
6. **Contention.** The η coefficients of `05_contention_and_congestion.md` apply to these costs as to any other. A dedicated circuit has no competing traffic inside the switch, but this series has found no public measurement that calibrates η for a circuit fabric, and the outer tier of §2.5 still shares block uplinks.
7. **Group sizes that are not a power of two.** The hypercube wiring and the counts of §4.2 keep $\lceil \log_2 G \rceil$ steps for such a group, as the closed forms of `01_collective_algorithms.md` Appendix B do, and the overlapped schedule is not defined for it. The wiring of a group whose size does not fit the cube edge of a torus of cubes is not modelled either.
8. **Failures, spare ports and twisted wraparound links**, beyond what `02_topology_mapping.md` §3.4 says about the twisted torus.
9. **Which pairs a layout can join.** The formulas assume that any two ranks of the group can be joined, with an even $p$ split over the two sides of a two-sided switch (§1.3). Odd port counts, ranks on different switches and the cabling of a real machine restrict the wirings further.
10. **The fastest schedule for each wiring.** The costs are those of the schedules named, which are not always the best possible. The torus rows drive one dimension at a time, although splitting the vector would keep every dimension busy (§2.2); the hypercube and $4 \times 4 \times 4$ rows of §2.6 leave spare ports dark where they could double some partners; `bruck_a2a` uses each two-way circuit in one direction per step; the rotating exchange uses the fewest rounds and does not trade more rounds for more circuits per pair (§4.4); and on a mesh a one-step exchange of whole vectors beats the two-step forms at small payloads (§2.3), as a full-vector schedule does on the two-way ring (§2.2).

---

## Further reading

- **[APOLLO]** — the switch itself: mirror mechanism, port count, switching time, loss, and the spine-replacing deployment.
- **[TPU-V4]** — a torus of cubes joined by circuit switches, with per-job slice shapes.
- **[TOPOOPT]** — any-to-any wiring among servers, the comparison of switch technologies, and one-shot reconfiguration per job.
- **[JUPITER-EVOLVING]** — circuits between blocks of a packet-switched fabric.
- `02_topology_mapping.md` §3 and §4 for the torus and full-mesh formulas this note calls; `03_hierarchical_topologies.md` §2 for the composition used in §2.5.

Full citations are in `references.md`.
