# References

Every entry below was checked against its arXiv/journal listing (or the reference list of another paper) in the
session that wrote this file; wording about contents is paraphrased from abstracts/papers and kept deliberately
short. Where I could not confirm a detail it says so. **Read the literature itself before relying on any claim
here.** Nothing in this project shows that faster-than-light travel is physically possible.

## What the literature means for the project's goal (energy a human civilisation could supply)

* **The classical results point the wrong way for the goal.** Superluminal travel (in the senses of Olum and
  Gao-Wald) requires negative energy / NEC violation; Santiago-Schuster-Visser show generic warp drives violate the
  NEC; Barzegar-Buchert-Vigneron (2026) go further for the flat-slice, unit-lapse class (Alcubierre, Natario):
  the Eulerian energy density is `-Omega^2/(8 pi G) <= 0`, the ADM energy vanishes, and the "total negative
  energy" is not a physical mass (it depends on the foliation).
* **Reported reductions are large but disputed and error-prone.** Van Den Broeck's 1999 abstract changed from "grams"
  to "a few solar masses" after an arithmetic error was corrected (arXiv version history). Bobrick-Martire report
  roughly two orders of magnitude less negative energy than Alcubierre for their shell construction. Lentz,
  Fell-Heisenberg and Fuchs et al. claim positive-energy solutions; Barzegar et al. argue that most such claims must
  be reassessed. This project reproduces none of them.
* **Scale.** In `G = c = 1` the energy of a bubble of length scale `L` is `E = I * L * c^4 / G` with
  `c^4/G = 1.2e44 J/m` and `I` the dimensionless integral. One year of the world's primary energy (620 EJ) at
  `L = 1 m` needs `I <= 5e-24` (`warp-lab energy-scale`, `warp_lab.energy_scale`). The Alcubierre benchmark of
  `tests/test_eulerian_density.py` has `I = 0.893`, about 23 orders of magnitude above that budget.

## Foundations

| Paper | Link | Why it matters here |
|---|---|---|
| M. Alcubierre, "The warp drive: hyper-fast travel within general relativity", Class. Quantum Grav. 11, L73 (1994) | [arXiv:gr-qc/0009013](https://arxiv.org/abs/gr-qc/0009013) | The `alcubierre_benchmark` family; closed-form Eulerian energy density used in `tests/test_eulerian_density.py`. |
| J. Natario, "Warp drive with zero expansion", Class. Quantum Grav. 19, 1157 (2002) | [arXiv:gr-qc/0110086](https://arxiv.org/abs/gr-qc/0110086) | Shift-field warp drive without volume expansion; the model behind the shift-bump families. |
| C. Van Den Broeck, "A 'warp drive' with more reasonable total energy requirements", Class. Quantum Grav. 16, 3973 (1999) | [arXiv:gr-qc/9905084](https://arxiv.org/abs/gr-qc/9905084) | First energy-reduction construction (microscopic neck, large interior); cautionary version history (see above). |
| S. Krasnikov, "Hyper-fast interstellar travel in general relativity", Phys. Rev. D 57, 4760 (1998) | [arXiv:gr-qc/9511068](https://arxiv.org/abs/gr-qc/9511068) | A path-dependent alternative (Krasnikov tube); needs a path-based, not point-local, measure (backlog). |
| A. Everett, T. Roman, "A superluminal subway: the Krasnikov tube", Phys. Rev. D 56, 2100 (1997) | [arXiv:gr-qc/9702049](https://arxiv.org/abs/gr-qc/9702049) | Energy-condition analysis of the Krasnikov tube. |

## Limits, no-go results and critical analyses

| Paper | Link | Why it matters here |
|---|---|---|
| M. Pfenning, L. Ford, "The unphysical nature of 'warp drive'", Class. Quantum Grav. 14, 1743 (1997) | [arXiv:gr-qc/9702026](https://arxiv.org/abs/gr-qc/9702026) | Early energy-requirement analysis for Alcubierre bubbles; motivates the wall-thickness and scale questions. |
| K. D. Olum, "Superluminal travel requires negative energies", Phys. Rev. Lett. 81, 3567 (1998) | [arXiv:gr-qc/9805003](https://arxiv.org/abs/gr-qc/9805003) | Basis of the planned "time advance needs NEC violation" consistency check. |
| S. Gao, R. Wald, "Theorems on gravitational time delay and related issues", Class. Quantum Grav. 17, 4999 (2000) | [arXiv:gr-qc/0007021](https://arxiv.org/abs/gr-qc/0007021) | Time-delay theorems under the NEC; the same consistency check. |
| F. Lobo, M. Visser, "Fundamental limitations on 'warp drive' spacetimes", Class. Quantum Grav. 21, 5871 (2004) | [arXiv:gr-qc/0406083](https://arxiv.org/abs/gr-qc/0406083) | Abstract: even at low speeds the net negative energy is a significant fraction of the ship's mass. |
| S. Finazzi, S. Liberati, C. Barcelo, "Semiclassical instability of dynamical warp drives", Phys. Rev. D 79, 124017 (2009) | [arXiv:0904.0141](https://arxiv.org/abs/0904.0141) | Quantum-field-theory effects on dynamical bubbles (relevant to `dynamic_pulse`); no such constraint is applied by this project. |
| J. Santiago, S. Schuster, M. Visser, "Generic warp drives violate the null energy condition", Phys. Rev. D 105, 064038 (2022) | [arXiv:2105.03079](https://arxiv.org/abs/2105.03079) | NEC violation is generic; the project's `nec_violation_integral` measures it. |
| S. Schuster, J. Santiago, M. Visser, "ADM mass in warp drive spacetimes", Gen. Relativ. Gravit. (2022/23), DOI 10.1007/s10714-022-03061-9 | [arXiv:2205.15950](https://arxiv.org/abs/2205.15950) | Mass/energy bookkeeping for warp drives; context for the "total energy" caveat. |
| A. Barzegar, T. Buchert, Q. Vigneron, "General formalism, classification, and demystification of the current warp-drive spacetimes" (Feb 2026) | [arXiv:2602.16495](https://arxiv.org/abs/2602.16495) | Eulerian energy `-Omega^2/(8 pi G)`, vanishing ADM energy, foliation-dependent total energy, no superluminal globally hyperbolic flat-slice drives, positive-energy theorem results. Shapes how `energy-scale` output must be read. |

## "Physical" (positive-energy) warp-drive claims and tools

| Paper | Link | Note |
|---|---|---|
| A. Bobrick, G. Martire, "Introducing physical warp drives", Class. Quantum Grav. 38, 105009 (2021) | [arXiv:2102.06824](https://arxiv.org/abs/2102.06824) | Shell-based, subluminal, positive-energy constructions; reports a large reduction of the negative-energy requirement for Alcubierre-type bubbles. |
| E. W. Lentz, "Breaking the warp barrier: hyper-fast solitons in Einstein-Maxwell-plasma theory", Class. Quantum Grav. 38, 075015 (2021) | [arXiv:2006.07125](https://arxiv.org/abs/2006.07125) | Positive-energy superluminal soliton claim; disputed in the later literature above. |
| C. Fell, L. Heisenberg, "Positive energy warp drive from hidden geometric structures", Class. Quantum Grav. 38, 155020 (2021) | [arXiv:2104.06488](https://arxiv.org/abs/2104.06488) | Positive-energy shell construction. |
| (Fuchs et al.) "Constant velocity physical warp drive solution", Class. Quantum Grav. (2024), DOI 10.1088/1361-6382/ad26aa | [doi](https://doi.org/10.1088/1361-6382/ad26aa) | Constant-velocity, positive-energy shell solution (author list and arXiv number not confirmed here). |
| C. Helmerich et al., "Analyzing warp drive spacetimes with Warp Factory", Class. Quantum Grav. (2024), DOI 10.1088/1361-6382/ad2e42 | [arXiv:2404.03095](https://arxiv.org/abs/2404.03095) | Numerical toolkit for evaluating warp-drive stress-energy; the natural external cross-check for this project's evaluator. |
| J. Rodal, "A Closer Look at Natario's Zero-Expansion Warp Drive" (Dec 2025, arXiv preprint) | [arXiv:2512.19837](https://arxiv.org/abs/2512.19837) | Reports Natario's curvature invariants about 35x Alcubierre's at identical bubble parameters. Single-author preprint; claim not independently checked. |

## Data and software references used in the code/docs

| Source | Link | Used for |
|---|---|---|
| Energy Institute, *Statistical Review of World Energy 2024* (summary of the release: world primary energy 2023 = 620 EJ) | [summary](https://dieselnet.com/news/2024/06energyreview.php) | The "humanly achievable" benchmark in `warp_lab/energy_scale.py` (620e18 J). |
| JAX installation guide, [docs.jax.dev](https://docs.jax.dev/en/latest/installation.html) (CPU `pip install -U jax`; NVIDIA wheels for Linux only, native Windows CPU-only, WSL2 experimental; driver >= 525 for CUDA 12 and >= 580 for CUDA 13; NCCL needed only for multi-GPU; `jax[cuda12]`/`jax[cuda13]` pull NVIDIA pip wheels, `-local` variants do not) | [docs.jax.dev](https://docs.jax.dev/en/latest/installation.html) | The GPU install policy: CPU-only by default, opt-in `gtx1650s` lean profile or `full` (`warp_lab/tensors/gpu_profiles.py`, `scripts/install_jax_gpu.py`). |
| PyPI metadata of `jax`, `jax-cuda12-plugin`, `jax-cuda13-plugin` and the `nvidia-*-cu12` wheels (0.12.0.1 / 2026-10-24; queried through the PyPI JSON API and `pip install --dry-run`, plugin wheel unpacked and inspected with `readelf`/`strings`) | [pypi.org/project/jax-cuda12-plugin](https://pypi.org/project/jax-cuda12-plugin/) | Which NVIDIA wheels each command pulls (7 lean, 13 full) and their sizes (~1.46 GB vs ~3.07 GB). My own measurement; it will drift with new releases. |
| GeForce GTX 1650 SUPER specifications: TU116 (Turing), compute capability 7.5, 4 GB GDDR6, FP64 138 GFLOPS (1:32) | third-party spec databases (e.g. sysrqmts.com, guru3d.com reviews) | The card the lean profile targets. Not an NVIDIA page; confirm with `nvidia-smi --query-gpu=name,compute_cap`. |

## Not verified in the session that wrote this file (look up before citing)

L. Ford, T. Roman, quantum-inequality papers (e.g. "Quantum field theory constrains traversable wormhole
geometries", Phys. Rev. D 53, 5496 (1996), arXiv:gr-qc/9510071, cited by Pfenning-Ford); Mattingly et al., curvature
invariants of the Alcubierre and Natario drives; S. Hiscock, quantum effects in the Alcubierre spacetime;
H. White's oscillating-bubble energy estimates; the Morris-Thorne wormhole and Israel junction-condition literature.
Their inclusion in the backlog (docs/HANDOFF.md section 7) is a suggestion, not an endorsement.
