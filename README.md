# Q-LEARN | Neural Hamiltonian control

This edition runs both trained networks from the supplied project. The live loop reuses the original 51-ion encoder, adds a readout calibrated for ten-ion probes, estimates a time-dependent Hamiltonian and applies a virtual correction after each observation. A separate experiment then freely refits all 100 coefficients from fresh simulated shots. The dashboard exposes the original predictions, latent activations, physical estimates, controller commands and benchmark results.

## Run the presentation

1. Extract **QLearn_Neural_Lab.zip**. In VS Code open the **QLearn_Neural_Lab** folder containing this README and run_lab.py.
2. On your Mac open Terminal → New Terminal and run:

   ```bash
   bash Start_Mac.command
   ```

   The launcher creates or reuses a project .venv and opens the local dashboard. Install Python 3.12 or 3.13 first if needed. First setup needs internet for NumPy, SciPy and Matplotlib. Leave this terminal open. If port 8765 is in use, run `bash Start_Mac.command --port 8766`.
3. Start in **Drift challenge**. Use **Play challenge** or jump to cycle 4 to see the injected disturbance and cycle 11 to see its removal. Then open **Training evidence** and select a measured trace or a forecast setting. Use **Run a checkpoint on demand** to evaluate a new input. In CNN mode change the masking start. In forecast mode choose a source time and see the predicted and measured profiles for all 51 ions.
4. Click **Start live run**. The lab evaluates the two original networks, reconstructs the baseline from the experimental shots, then computes neural control and independent measurement audits as the cycles arrive. During the run, live events select the relevant view. At completion open **Neural feedback**, inspect a cycle and expand **Inside the network at this cycle**. The time slider and **Play cycles** inspect the completed trajectory.
5. The included **Neural_Demo_Guide.pdf** has a timed script and a walkthrough of the challenge. **Drift_Challenge_Figure.png** is a slide-ready figure from the bundled run. **Q_LEARN_Neural_Replay.html** is a self-contained presentation fallback. It plays saved results; the local server handles fresh inference and new experiments.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_lab.py --serve --open
```

**Linux / manual macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_lab.py --serve --open
```

## When the spin traces overlap

The three traces in **Spin dynamics** show the static actuator fit against the selected design target. Select **Error from target** to subtract the target at every sampled time, using a zero-centred axis in the observable’s original units. The two RMS values cover the full trace for the selected ion and observable. In the bundled 4 ms Néel run, original and retuned ion-1 Z errors are 0.05433 and 0.03989.

**Drift challenge** tests the neural controller separately. Its target is the archived Hamiltonian. Cycles 1–3 are undisturbed. Cycles 4–10 add 84 rad/s of uniform Z, −44 rad/s of field gradient and 40.5 rad/s to the shared nearest-neighbour XY direction. In cycles 11–14 the injection returns to zero. These fixed amplitudes are inside the calibration box. The new experiment uses the existing frozen network, calibration, bounded controller and measurement model, with its own seeded shot stream. Read the three traces as follows.

- **Feedback off** gives the coefficient RMS error from the same injected drift with actuation disabled.
- **Before this command** is the actual drift plus the controller’s previous command.
- **After neural command** is the implemented Hamiltonian after applying the current setting. It becomes the starting point for the next cycle.

RMS covers all 100 coefficients. The **What did the network identify?** graph shows signed values for each of the three directions; compare the estimate with the true residual at the probe. The estimator only sees sampled features. Ground truth becomes available for scoring in simulation. Finite-shot noise can produce a command even during quiet cycles.

In the default seed-42 challenge, the off trace is 32.86 rad/s during the hold. After the first two commands the active trace reads 18.07 and 6.67 rad/s. On cycle 11, the previous command leaves a 30.69 rad/s error after the disturbance disappears. The new command reduces this to 6.55 rad/s. **drift_challenge.json** in every new run contains the underlying records.

The table below the challenge uses a separate varying-drift benchmark. Intervals come from 10,000 whole-seed paired bootstrap samples (seed 103019), recomputing the percent reduction in pooled RMS for each draw. Twelve runs give limited precision. The interval against the random encoder includes zero.

## What your trained models do

| Artifact | Original supervised signal | Role here |
|---|---|---|
| upstream/models/best_masked_dynamics.pt | Hidden probability samples from real Rabi/Ramsey traces | Original 408,785-parameter CNN reconstructs masked 64-point windows. The default mask is indices 21–41. |
| upstream/models/hamiltonian_nn_best.pt | Next-time marginals of 51 ions | Original 47,875-parameter network makes all 400 monitored one-step forecasts. Its frozen 48-dimensional encoder also supplies the representation used for ten-ion feedback. |
| neural/transfer.npz | Known parameters of simulated ten-ion calibration systems | New regularised readout translates the frozen encoder's activations into three physical drift estimates. Also includes the calibration grid and comparison heads. |
| inputs/hamiltonian_10.npz | Experimental 10-ion Pauli equations | Full-data 100-parameter baseline. Every live run rebuilds it from the original measurement archive. |

The portable CPU runtime reads the actual SHA-256-pinned float32 PyTorch state dictionaries and implements their archived forward equations with NumPy and SciPy. The two original training scripts and .pt files are in **upstream/**. It requires no retraining, PyTorch installation, cloud service or IBM credentials. The original decoder is used for the 51-ion forecast. The ten-ion control path uses the encoder followed by the new readout. The masked CNN demonstrates its original experimental task. It issues no retuning commands.

**51-ion evidence.** The 500-epoch history selects epoch 397. Re-evaluating the weights gives RMSE 0.15628957, matching the logged 0.15628958, on all 40 monitored settings, 10 transitions and 51 ions. Persistence gives 0.05192975. A training-only time-conditioned mean gives 0.27059055. The monitored settings were used for checkpoint selection. Each forecast receives the current measured marginal vector. The original code uses (source_time_us + 1) / 1000 as its feature for a transition whose target is 100 µs later. This edition preserves that exact input convention.

**CNN evidence.** The saved run history reaches epoch 428; its minimum recorded validation loss occurs at epoch 216. The original split shuffled an unordered Python set and did not save split IDs. We identified the archived test-preview window by an exact trajectory match to a unique window in the prepared data. The other windows are labeled illustrative. Scores on these windows are examples rather than aggregate out-of-sample estimates. The plotted inference uses the saved best weights. The last logged preview came from a different training epoch.

## The closed-loop experiment

### 1. Establish the baseline

Load both experimental preparations, recover Pauli observables from settings in batches of 25 and refit the available integral equations. The final matrix is 850 × 100 with rank 100; the live coefficients agree with the archived fit within 2 × 10⁻¹² rad/s in the reference run. The operator families are BᵢZᵢ, JxxᵢⱼXᵢXⱼ and JyyᵢⱼYᵢYⱼ. Ion 1 is the least significant bit. The coefficients multiply Pauli matrices directly, with angular-frequency units. See PHYSICS.md for conventions and the older static-retuning and GRAPE experiments.

### 2. Probe the current virtual plant

The neural feedback branch keeps the measured baseline as the reference. Hidden drift changes three quantities independently: a uniform Z field, a linear Z-field gradient, and a shared nearest-neighbour XY shift added to both XX and YY. This lets ten fields and eighteen couplings vary. The other 72 pair coefficients remain at the baseline. Different three-direction estimates can produce different Hamiltonians at every cycle. The physical-time probe is 750 µs; the 14 feedback cycles are indexed events, not guaranteed real-time hardware deadlines.

A fresh alternating |+X⟩ / |+Y⟩ product state evolves under the current full 1,024-amplitude Hamiltonian. Three ensembles measure all ions in X, Y or Z. From their joint bitstrings obtain exactly 51 probabilities in fixed order:

- X basis: ten one-bit probabilities, then nine nearest-pair odd-parity probabilities.
- Y basis: the same 19 quantities.
- Z basis: ten one-bit probabilities, then odd parities for ion pairs (1,4), (4,7) and (7,10).

Thus the transferred model sees a new measurement protocol. These inputs are ten-ion features with a documented mapping. The original 51-ion training examples contain 51 distinct single-ion marginals. The shared input width alone would not give physical meaning to a new output. Simulator calibration and separate tests establish the ten-ion readout.

### 3. Estimate H(t) and apply a command

Pass each feature vector and the fixed time feature 0.751 through the original frozen encoder. Standardise each latent coordinate using training statistics. A ridge readout estimates the three residual drifts. Its 48 signed contributions plus an intercept can be inspected individually in the dashboard. Bounds in rad/s are ±140, ±110 and ±90. The coefficients of the current Hamiltonian estimate equal the experimental reference plus the drift combination. The estimator sees only measurement features; the simulator keeps ground truth separately.

The controller subtracts 0.84 times the estimated residual from the previous command and clips to the actuator ranges. Apply the new command to the plant. The next probe evolves under the changed Hamiltonian. The readout's per-cycle fitted estimate, predicted post-command Hamiltonian, implemented plant, previous command and new command are exported. Probe overlap compares the entire simulated state at 750 µs against evolution under the baseline for this input.

### 4. Verify with new measurements

After **each** direct-neural command, an independent audit uses two preparation states, 200 measurement settings, and four times through 600 µs to refit all 100 coefficients. At the default 2,000 shots per setting, preparation and time, the audit samples 3.2 million virtual shots per cycle as joint multinomial histograms. It is a deliberately expensive verification instrument, excluded from the online controller's shot budget and observer latency. Audit output never feeds back into the simulator's correction. The full-rank measured refit is generally noisy. The dashboard makes each audit coefficient inspectable beside the implemented value. No physical ion or laser was actuated.

### 5. Calibrate and test on separate systems

The new head is trained on 512 distinct simulated Hamiltonians with calibrated coordinates sampled uniformly in the declared box (seed 49013). Four independent shot draws per training system use 256, 512, 1,000 and 2,000 shots per basis. Features are standardised and the same ridge penalty is used for the learned-, random- and raw-feature heads. Calibration is done ahead of the presentation. It never updates the archived experimental neural weights.

The grid comparator uses 343 templates (7 × 7 × 7). The neural-assisted physics alternative scores a 27-point neighbourhood suggested by the neural head. Both apply the same continuous finite-difference Jacobian refinement. Equal-budget previous-estimate, random-feature and raw-feature alternatives are included. The direct neural arm runs one forward inference with zero grid-template scores. The raw and random direct arms also use zero grid scores. Candidate counts measure physics-table comparisons. Wall-clock observer timing includes neural inference where applicable and excludes simulated measurements, calibration and audits.

All eight arms get the same unknown drift sequence, the same probe and shot budget, and paired random uniforms at each cycle. Each arm's measurements respond to its own previous commands. Hidden drifts never enter the estimator or controller. Independent head-only tests use 96 continuous test systems (seed 78321) and identical measured inputs across heads. The 12-seed controller benchmark uses seeds 701–712 and 1,000 shots per basis. The dashboard is explicit about these saved benchmark runs versus the current live run.

## What the comparisons establish

**Residual RMS** averages the squared post-command deviation from the target over all 100 Hamiltonian coefficients, all 14 cycles and, for the pooled comparison, 12 seeds. Seventy-two coefficients are fixed by the drift model. To express this same error over only the 28 affected coefficients, multiply by √(100/28). The percentage reductions stay the same.

| Controller / reference | Pooled residual RMS (rad/s) | Grid scores per control cycle |
|---|---:|---:|
| Feedback disabled | 17.882 | 0 |
| Direct trained neural encoder + calibrated head | 5.426 | 0 |
| Direct random encoder + calibrated head | 5.553 | 0 |
| Direct raw features + calibrated head | 5.789 | 0 |
| Exhaustive physics grid + local refinement | 5.696 | 343 |
| Trained-encoder shortlist + local refinement | 5.696 | 27 |
| Raw or random shortlist + local refinement | 5.696 | 27 |
| Previous-estimate shortlist + local refinement | 5.756 | 27 |

The direct trained head reduces pooled coefficient RMS by **69.66% versus feedback disabled** and **6.27% versus the direct raw-feature head**. It beats the direct raw comparator on 9 of 12 seeds and the direct random comparator on 7 of 12. The improvement attributable to the pretrained representation is modest in this model. The large open-loop change also includes calibration and feedback. On the displayed seed 42, the direct raw comparator actually performs better than direct neural. The equal shortlist results show that the reduced search budget is not unique to neural proposals. In the test environment the vectorised exhaustive lookup was faster in wall time than the neural-plus-physics shortlist. Device efficiency, experimental gate fidelity, physical energy use and a general speedup have not been measured.

## Reproduce / inspect

Use the environment's Python from the project root. In the examples replace `python` with `.venv/bin/python` if needed.

```bash
python run_lab.py                          # complete new run, unique output folder
python -m unittest discover -s tests -v    # tests of physics, inversion, networks and feedback
python -m lab.neural_control               # recalibrate transfer heads and repeat the benchmark
python build_replay.py --run results/phase3/demo --out My_Replay.html
```

For the archived 51-ion split and masked dataset preparation, see **lab/networks.py** and the original training source in **upstream/backend/**. To rebuild the neural evidence input cache, run `python -c "from lab.networks import make_examples; make_examples()"`. For machines with CPU PyTorch installed, **check_pytorch.py** optionally compares direct PyTorch inference using the original classes with the portable outputs and latent vectors. The supplied runtime was tested using its portable forward implementation; the optional PyTorch check requires a separate PyTorch installation.

For a different live experiment, change the settings or supply a JSON config to `python run_lab.py --config my.json --out results/phase3/my_run`. The neural branch uses the seed and readout shot count; verification shot count controls its audit precision. Its calibration fixes the probe, duration and reference Hamiltonian. The separate spin-dynamics, static retuning and GRAPE branches use the selected preparation, duration and design target. The additional **Drift tracking** tab is the original one-parameter physics-only demonstration.

**Outputs.** Each run folder contains **checkpoint_inference.json**, **neural_feedback.json** with all five Hamiltonian views per cycle (hidden, neural estimate, predicted after, actual after, independent audit), each controller arm, per-seed benchmark and all runtime timings, plus the original dynamics, pulse and retuning files. **neural/transfer.npz** contains full calibration coefficients and lookup data. **neural/checkpoints.json** records original checkpoint hashes. The upstream project files are bundled for provenance. The primary dashboard and run outputs use the new lab entry point; no existing training run is restarted.

Experimental ion-chain data provenance: [Zenodo 17750419](https://zenodo.org/records/17750419). Rabi/Ramsey provenance: [Zenodo 15797402](https://zenodo.org/records/15797402).
# Q-Learn-Simulation
