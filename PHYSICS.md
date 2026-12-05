# Physics reference from the Phase 3 control laboratory

The current entry points and neural demonstration are in README.md. The following describes the original physics, static-retuning, tracking and GRAPE modules.




| Step | Source | Computation and meaning |
|---|---|---|
| Live identification | Original ten-ion archive, two experimental preparations | Decode the first four times, infer the basis for each setting from time zero, build Pauli traces and solve the growing integral inverse problem. Admissions are paced for the audience; solver updates are computed when the settings are admitted. |
| Static retuning | Full live experimental-data fit + design target | Seven bounded virtual actuators minimise coefficient mismatch. The resulting Hamiltonian is used to evolve an actual state vector. |
| Before/after measurement | Three simulated chains | Evolve original, retuned and target from the same state on the same grid; compute observables and draw independent computational-basis shots. |
| Re-identification | Fresh simulated X/Y/Z-basis records | Use both preparation states and 200 experimental basis schedules on each virtual plant. Refit all 100 parameters from independent shot streams before and after applying the controls. |
| Drift feedback | Hidden time-varying uniform Z offset on the retuned virtual plant | Fresh joint measurements give an offset estimate each cycle. The controller updates its bounded field command. |
| GRAPE | Statically retuned Hamiltonian, two time-dependent Z controls | Optimise a short pulse sequence for endpoint state overlap with the chosen target evolution. Propagate the returned pulse sequence again independently. |

The holdout experiment from the Q-LEARN evaluation is available under **Identification → Explore held-out experimental trajectories** in the live lab. Across 1,020 measured observables, its predictive RMSE is 0.21263; persistence yields 0.18047. This independent question is more demanding than fitting the measurement equations. To replay the holdout evaluation itself, run `python inputs/holdout.py --repo . --out results/phase3/holdout_replay` in the project root.

## Model and readout conventions

The authoritative Phase 2 file is **inputs/hamiltonian_10.npz**, array **coefficients**, with string array **labels**. The reference is the full-data least-squares fit. Equation-subsampling means would answer a different statistical question. Both array order and numerical finiteness are validated. The code checks that the final cumulative fit agrees with the authoritative coefficients to 1e-7 rad/s. The included data archive has SHA-256 8060f1abb5566f5bd7a560610a7481421baa91d9ff0c4ff649778996c1c8b66e.

H/ℏ = Σ Bᵢ Zᵢ + Σᵢ<ⱼ (Jˣˣᵢⱼ XᵢXⱼ + Jʸʸᵢⱼ YᵢYⱼ). Terms are ten B fields followed by 45 lexicographically ordered XX pairs and 45 YY pairs. Coefficients multiply Pauli matrices directly, in radians per second. Ion 1 is bit zero, the rightmost bit in a printed computational basis string. A one bit has Z eigenvalue −1. State 1 uses the product Bloch vector (sin(0.33π), 0, −cos(0.33π)); state 2 uses (0,1,0). The other initial states are user-selected preparations. The default Néel ket is |1010101010⟩ in the printed convention.

The Hamiltonian is a Hermitian 1,024 × 1,024 sparse matrix. SciPy's expm_multiply computes its exponential acting on the input state. Display times are milliseconds; propagation uses seconds. Saving 81 times is an output sampling choice. The physical model describes effective internal spins. Spatial positions on the dashboard are schematic. The model has no motional modes, laser transfer function or dissipative channel.

Observables include all ten local X/Y/Z expectations, all 45 ZZ pair expectations, full bitstring probabilities, squared state overlap, and the pure-state entanglement entropy of the five-ion half-chain in bits. Pair expectations are raw products, not connected correlations. Bitstring counts are stored as complete histograms indexed by the **bitstrings** array; empirical marginals and pair products use the same joint shots. The independent verification uses additional simulated measurement settings and a separate shot budget.

## Identification and control mathematics

**Archived inverse problem.** Each of 200 settings contains two states, four used times (0, 500, 1,000, 1,500 µs) and 200 shots per state and time. That gives 320,000 records used in identification. An N-bit Walsh transform of each per-setting histogram gives all measured parity products. Their signs, term labels, inferred bases and commutators use the Q-LEARN conventions. For each observable O, trapezoidal integration gives M[k,j] = ∫⟨i[Pj,O]⟩dt and b[k] = ⟨O(T)⟩−⟨O(0)⟩. A row is admitted only if its required strings have coverage. The first subset has rank 32 and returns a minimum-norm estimate. The full system has 850 rows, 100 columns, 20 excluded candidates, rank 100 and condition number 11.419. SVD cutoff is 1e-10. The 25-setting batch order is file-number order and is used for demonstration.

**Virtual actuators.** Let x run linearly from −1 through +1 along the chain. B receives an offset, a term proportional to x and a term proportional to x²−mean(x²). The three amplitudes have bounds ±180, ±160 and ±160 rad/s. Fractional XX and YY changes each have a global gain bounded by ±0.55 and an additive nearest-neighbour-only gain bounded by ±0.30. Pair gains scale the original corresponding pair coefficient. Weighted loss is (MSE of ten B + MSE of 45 XX + MSE of 45 YY)/3, in (rad/s)². Bounded L-BFGS-B uses the analytic gradient of this quadratic. The dashboard reports the termination and bounds. A target can lie outside the reachable set.

**Targets.** The uniform target sets every B to 100 rad/s. At distance d each XX/YY pair is set to the average of both fitted families at that distance. The reachable target adds 75−95x rad/s to B and scales XX and YY by 0.82 and 1.18. These are chosen engineering objectives. To specify another one, download the target JSON from Retuning, edit its coefficients, select **Import target JSON**, choose the file, and start a run. Preserve units, ordering and bit convention. The local UI limits magnitude to 2,000 rad/s per term for interactive compute cost.

**Fresh re-identification.** The simulation rotates its state into the same per-setting Pauli measurement bases and draws independent multinomial counts for both preparations. A new inverse fit uses 0, 200, 400 and 600 µs to reduce integration bias. The model-generated results test code and control consistency under specified noise. Calibration error, neglected physical terms and device drift require independent device data.

**Drift tracking.** A fresh |+⟩ product state evolves for 850 µs per probe under the full retuned Hamiltonian plus an unknown uniform Z shift. One joint measurement ensemble uses X on all ions, a second uses Y, each with 512 shots. A model-based likelihood compares both histograms with 81 precomputed candidate offsets between −200 and +200 rad/s; local quadratic interpolation refines the maximum. The controller uses u_new = clip(u_old − 0.82 × estimated residual, −125, +125) rad/s. The command is applied to the effective field and persists into the next probe. The injected drift varies smoothly and has a step at cycle 6. Its truth is available only to the virtual plant and scorekeeper. The reported post-update residual uses known simulated truth; the next cycle takes new shots after the drift moves. The two RMS metrics label their timing explicitly. Drift cycles are independent state preparations, not a continuously observed single wavefunction.

**Pulse control.** Six equal-time slices shape two spatial Z profiles, x and alternating signs, each bounded by ±250 rad/s. The objective is 1−|⟨ψtarget(T)|ψpulse(T)⟩|² for the chosen input and time. GRAPE propagates forward states and backward adjoints; augmented sparse exponentials apply each slice's Fréchet derivatives. L-BFGS-B uses those derivatives and 60 iterations at most. A separate forward propagation verifies the accepted waveform. State overlap depends on the selected input. A gate-fidelity claim would require a process-level evaluation. The drift-tracking experiment and GRAPE are separate branches from the static retuned plant.

## Reference results and project layout

| Seed 42, Néel, 4 ms | Original | Retuned |
|---|---:|---:|
| Weighted mismatch (rad/s)² | 1,890.67 | 457.75 |
| Fresh-shot reidentified mismatch (rad/s)² | 2,065.58 | 520.86 |
| Local Z trajectory RMSE against design | 0.06617 | 0.04985 |
| ZZ trajectory RMSE against design | 0.04220 | 0.03464 |
| Final state overlap with design | 0.56198 | 0.65904 |
| Final bitstring total variation against design | 0.33411 | 0.29118 |

GRAPE brings the final state overlap to 0.68409. In the separate tracking experiment the hidden field has RMS 44.16 rad/s with the command disabled, pre-update RMS 23.12 rad/s with previous feedback applied, and post-update RMS 5.52 rad/s. The simulation and new shot draws can change with seed, input, time, target or model. Matrix rank and small norm drift do not establish device accuracy.

- **lab/physics.py** constructs spin Hamiltonians, observables, design targets and actuators.
- **lab/identify.py** implements the cumulative real-data fit and fresh-shot re-identification.
- **lab/pulses.py** implements the GRAPE gradients and independent waveform propagation.
- **lab/tracking.py** implements shot-based drift sensing and feedback.
- **lab/experiment.py** executes each stage and writes the run bundle.
- **web/** contains the dashboard and the earlier experimental validation viewer.
- **inputs/** contains the authoritative fit, raw archive, original inference implementation and the retrospective holdout results.
- **results/phase3/demo/** contains the full verified presentation run. Outputs include the three Hamiltonians as structured JSON, optimisation history, all dynamics and shots in NPZ, four figures, pulse sequences, drift cycles and identification history. Integration is additive and uses a dedicated local port.
- **tests/** contains checks on the physics, live replay, actuator bounds, fixed seed sampling, feedback timing and pulse gradients. The reference run used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8.

## Sources

Joshi, Kranzl, Franke, Roos and Blatt, *Bounded-Error Quantum Simulation via Hamiltonian and Lindbladian Learning*, Zenodo record 17750419 (2025). The bundled state1_2.zip matches the dataset record. The supplied Q-LEARN research package provides the source reconstruction and retrospective evaluation. [Dataset](https://zenodo.org/records/17750419) · [SciPy exponential action](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.expm_multiply.html) · [Khaneja et al., optimal control of coupled spin dynamics](https://doi.org/10.1016/j.jmr.2004.11.004).
