# Proposed legacy Kepler / SM37 execution tier

**Status:** design proposal only. No SM37 support is enabled or claimed. This is a downstream research branch, not an upstream change or hardware release.

## Scope and evidence

Baseline: `magnitudedev/magnitude@b0da8c12e707c2f49fd450ed3ba4899f2bbbbd1c` (fork main at proposal time). Target: Linux x86-64 on Westmere and later, R470, a pinned CUDA 11.x toolchain that can produce `sm_37` code, one Tesla K80 GK210 die first. The eventual lab compares the same workload on the Mac Pro and PCIe Gen3 host. Four K80 boards are eight independent nominal 12 GB device stores, not a flat 96 GB allocation. No other card or OS is qualified by this proposal.

Upstream's [compatibility contract](compatibility.md) deliberately sets the CUDA floor at SM80 and R525 and uses newer tensor operations and CUDA graph mechanisms. [Architecture](overview.md), [topology](device-topology.md), [tuning](tuning.md) and [precision](precision.md) define the boundaries that the compatibility tier must preserve. Keep all existing modern CUDA, Vulkan, Metal, CPU and other platform behavior unchanged.

Reference-only source snapshots:
- [llm.asm MIT source and SM37 work](https://github.com/dlworrell/llm.asm/tree/6bea1fce8a36ec486e214615c794a643c3a4a23b)
- [openCUDA reference](https://github.com/dlworrell/openCUDA/tree/c5e4b7e205ad27345a912e74c5c4bb290483ac90)
- [NVIDIA Kepler tuning guide](https://docs.nvidia.com/cuda/archive/11.6.1/kepler-tuning-guide/index.html)
- [NVIDIA R470 supported hardware](https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-470-223-02/index.html)

Confirm each actual kernel's provenance, representation contract and applicable license before reuse; preserve copyright, notices and credit. Do not copy binaries or add unverified third-party components.

## Adapter boundary

The engine owns model, request, placement and generation policy. Seismic owns checked numerical contracts, compilation, physical resources and execution. Add a narrow legacy capability tier at Seismic's CUDA backend boundary, reusing common components where compatible. Do not globally reduce the modern floor, spoof a device feature, spoof driver version or declare an unimplemented operation successful.

| Source seam | Required work |
| :-- | :-- |
| `inference/seismic/backends/cuda/src/profile.rs` | Exact legacy admission and reported capability facts; no SM80 feature assumptions. Preserve typed rejection for unsupported devices. |
| `inference/seismic/backends/cuda/src/driver.rs`, `open.rs` | Enumerate R470 exports from documented driver ABI and qualify an explicit ordered stream/event submission mechanism. Newer graph-only functions must not be mandatory in the legacy tier. |
| `inference/seismic/backends/cuda/src/nvrtc.rs`, `toolchain.rs`, `compile.rs`, `ptx.rs` | Build only with a pinned verified CUDA 11.x/SM37 toolchain or audited compatible PTX; separate cached artifacts by arch, driver, toolchain, source, ABI, numeric representation and capability. |
| `inference/engine/kernels/kernels/*.seismic`, native CUDA sources | Respect each typed contract; only register qualified legacy kernels. No BF16 tensor MMA, cp.async, or unsupported atomics/instructions. Use Kepler-compatible arithmetic and loads; match semantics, not just function names. |
| `inference/seismic/discovery`, topology, memory and runtime | Report separate device stores, host RAM grants, explicit copies and real transfer topology; never fabricate pooled VRAM or assume peer access across the enclosure. |

Graph fallback must preserve dependency ordering, completion, cancellation semantics and buffer lifetimes. Never emulate a successful graph API with a no-op. CPU fallback, if allowed, is explicit and visible; do not silently change device placement or precision. A backend must fail with a typed unmet-capability reason when its necessary resources are missing.

## Work orders (one at a time, each reviewable)

- [ ] **WO-01: Legacy capability contract + discovery fixtures.** Inspect exact R470 driver exports and current admission checks. Add test fixtures for one GK210, unsupported older/modern devices and missing symbols; no device admitted for production yet. Verify existing SM80/R525 tests remain unchanged and missing capabilities are typed failures.
- [ ] **WO-02: Minimal legacy driver session.** Open one qualified context, allocate/copy/free a small buffer and submit one trivial kernel through a stream/event path. Test error propagation, synchronization, resource cleanup, failure/cancellation handling and no symbol spoofing. Verify on licensed R470 hardware after cooling safety acceptance; no benchmark claim from mock-only tests.
- [ ] **WO-03: Legacy artifact formation.** Pin exact compiler/installer version, provenance and checksums; compile a trivial SM37 CUBIN/PTX through the selected formation mechanism; distinguish exact modern and legacy cache keys. Disassemble or inspect target, record compiler and driver versions, compare host/reference results. No automatic driver install or unsupported OS changes.
- [ ] **WO-04: One typed matrix-vector operation.** Start with one Q8_0 candidate if magnitude representation, strides, shapes, accumulator, residual and alignment actually match llm.asm. Otherwise create a separately specified adapter/repacking implementation. Test nonempty, zero-width, boundary, invalid shape, signed and extreme cases against CPU oracle, with bounds validation. Never assume llm.asm's kernel API and magnitude's ABI are interchangeable. Register only that tested contract.
- [ ] **WO-05: Minimal dense model path.** Inventory required operations for one explicitly supported small GGUF model. Port each uncovered operation in its own change, qualify precision/reference parity and error cases. Use one model forward step and then a complete generated token, checking logits, accepted tokens and memory lifecycle. No statement of general model support.
- [ ] **WO-06: Measure single-die and host differences.** Use upstream `mrig` instruments (see root and inference AGENTS) after correctness, same model/quantization/context/batch and exact source. Report actual vs modeled rates, uncertainty, numerical results, device identity, time/power and host link. Compare both x16 link generations only where verified.
- [ ] **WO-07: Multi-die placement and explicit copies.** Verify same-board and cross-board transfer paths, test independent VRAM grants, budget failures, cancellation and ownership; compare a single model split across one/two/four/eight dies to independent requests. No NVLink assumption or linear speed extrapolation.
- [ ] **WO-08: Tiered expert streaming.** Only after dense parity and topology measurement, evaluate one supported sparse MoE family. Keep shared and hot expert weights in VRAM, rank host and disk tiers, benchmark prediction/prefetch with hit rate, transfer latency, prefill/decode separately and repeatable CPU reference. Do not assume SSD spill improves speed.
- [ ] **WO-09: Out-of-band tuning integration.** Feed measurements to the proposed local tuning agent as read-only telemetry; use controlled A/B evaluations and retain only reproducible validated gains. No agent authority over hardware cutoff, fault ladder, heartbeat, driver security, power limits, or physical cooling protection. Any later approved tuning of physical hardware is separately qualified.

## Acceptance and evidence

For each work order: focused correctness tests before timing; compile and lint according to upstream's current instructions, with `mrig check` where applicable and `mrig ab` for actual A/B hardware results. No test outcome is asserted here. Every report must identify exact source, code artifact, GPU identity/VRAM, driver, toolkit, CPU, OS, model/quantization, context, concurrency, link, temperature and power capture or explicit unknowns. Distinguish CPU/reference, simulation, actual device measurements, and unsupported. Protect the original main branch, preserve developer review/signing, and revert only the accepted legacy change on regression. A signed proposal is not hardware qualification. Independent fan/shutdown protection and powered testing gates remain mandatory.

## Decision

Review the architecture and ordering before implementation. The first implementation PR is WO-01 only. This document neither changes the compatibility floor nor contains executable code.
