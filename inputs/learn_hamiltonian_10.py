import io
import zipfile
import re
from pathlib import Path

import numpy as np
import scipy.io
import matplotlib.pyplot as plt


# ============================================================
# Q-LEARN
#
# REAL EXPERIMENTAL HAMILTONIAN LEARNING
#
# 10 trapped-ion experiment
#
# H = sum_i B_i Z_i
#   + sum_{i<j} Jxx_ij X_i X_j
#   + sum_{i<j} Jyy_ij Y_i Y_j
#
# Uses the integral Hamiltonian-learning method.
# ============================================================


ROOT = Path(__file__).resolve().parents[1]

ZIP_PATH = ROOT / "data" / "state1_2.zip"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

N = 10

# Experimental Hamiltonian-learning window
# 0, 0.5, 1.0, 1.5 ms
TIME_US = np.array([
    0,
    500,
    1000,
    1500
], dtype=float)

TIME_S = TIME_US * 1e-6

N_SETTINGS = 200
N_SHOTS = 200
N_BLOCKS = 4
SHOTS_PER_BLOCK = 50


# ============================================================
# PAULI REPRESENTATION
#
# 0 = I
# 1 = X
# 2 = Y
# 3 = Z
# ============================================================

def pauli_mul_single(a, b):

    if a == 0:
        return 1.0 + 0j, b

    if b == 0:
        return 1.0 + 0j, a

    if a == b:
        return 1.0 + 0j, 0

    table = {
        (1, 2): (1j, 3),     # XY = iZ
        (2, 1): (-1j, 3),

        (2, 3): (1j, 1),     # YZ = iX
        (3, 2): (-1j, 1),

        (3, 1): (1j, 2),     # ZX = iY
        (1, 3): (-1j, 2),
    }

    return table[(a, b)]


def pauli_mul(a, b):

    phase = 1.0 + 0j
    out = []

    for x, y in zip(a, b):

        p, z = pauli_mul_single(x, y)

        phase *= p
        out.append(z)

    return phase, tuple(out)


def i_commutator(a, b):
    """
    Returns:

        coefficient, PauliString

    such that

        i[a,b] = coefficient * PauliString

    """

    p1, q1 = pauli_mul(a, b)
    p2, q2 = pauli_mul(b, a)

    if q1 != q2:
        raise RuntimeError("Pauli multiplication failure")

    coefficient = 1j * (p1 - p2)

    coefficient = np.real_if_close(coefficient)

    coefficient = float(np.real(coefficient))

    if abs(coefficient) < 1e-12:
        return 0.0, None

    return coefficient, q1


# ============================================================
# FILE SORTING
# ============================================================

def file_number(name):

    m = re.search(r"(\d+)\.mat$", name)

    if m:
        return int(m.group(1))

    return -1


# ============================================================
# LOAD ONE STATE
#
# Each MAT:
#
#     dataT
#
# has 4 blocks.
#
# Each block:
#
#     21 x 51
#
# column 0 = time
# columns 1..50 = shots
#
# The 4 blocks are four batches of 50 shots:
#
#     4 x 50 = 200 shots
#
# per randomized setting.
#
# ============================================================

def load_state(z, state_name):

    names = [
        x for x in z.namelist()
        if x.startswith(state_name + "/")
        and x.endswith(".mat")
    ]

    names.sort(key=file_number)

    print(
        f"{state_name}: {len(names)} MAT files"
    )

    if len(names) != N_SETTINGS:

        raise RuntimeError(
            f"Expected {N_SETTINGS} settings, "
            f"found {len(names)}"
        )

    all_settings = []

    for name in names:

        raw = z.read(name)

        mat = scipy.io.loadmat(
            io.BytesIO(raw),
            squeeze_me=True,
            struct_as_record=False
        )

        if "dataT" not in mat:

            raise RuntimeError(
                f"{name}: missing dataT"
            )

        cells = np.asarray(
            mat["dataT"],
            dtype=object
        ).reshape(-1)

        if len(cells) < N_BLOCKS:

            raise RuntimeError(
                f"{name}: expected at least "
                f"{N_BLOCKS} blocks, found {len(cells)}"
            )

        blocks = []

        for block_index in range(N_BLOCKS):

            a = np.asarray(
                cells[block_index]
            )

            if a.shape != (21, 51):

                raise RuntimeError(
                    f"{name}, block {block_index}: "
                    f"expected (21,51), got {a.shape}"
                )

            times = a[:, 0].astype(float)

            shots = a[:, 1:].astype(np.uint64)

            # Verify timing.
            if not np.allclose(
                times[:4],
                TIME_US
            ):

                raise RuntimeError(
                    f"{name}: unexpected learning "
                    f"times {times[:4]}"
                )

            blocks.append(shots[:4])

        # blocks:
        #
        # 4 blocks
        # 4 learning times
        # 50 shots
        #
        # concatenate blocks -> 4 times x 200 shots

        shots = np.concatenate(
            blocks,
            axis=1
        )

        if shots.shape != (4, 200):

            raise RuntimeError(
                f"{name}: final shape "
                f"{shots.shape}"
            )

        all_settings.append(shots)

    data = np.stack(
        all_settings,
        axis=0
    )

    # settings x times x shots
    #
    # (200,4,200)

    print(
        f"{state_name}: loaded "
        f"{data.shape}"
    )

    return data


# ============================================================
# DECODE EXPERIMENTAL BITSTRINGS
#
# Raw integer -> 10 fluorescence bits.
#
# LSB convention:
#
# bit 0 = ion 1
# bit 1 = ion 2
# ...
#
# ============================================================

def decode_bits(values):

    values = np.asarray(
        values,
        dtype=np.uint64
    )

    bits = np.zeros(
        (len(values), N),
        dtype=np.int8
    )

    for q in range(N):

        bits[:, q] = (
            (values >> q) & 1
        ).astype(np.int8)

    return bits


def shots_to_pm1(values):

    bits = decode_bits(values)

    # computational basis:
    #
    # |0> -> +1
    # |1> -> -1

    return 1.0 - 2.0 * bits


# ============================================================
# INITIAL STATES
#
# State 1:
#
# exp[-i theta (-Y)/2] |1>
#
# theta = 0.33 pi
#
# Bloch vector:
#
# X = sin(theta)
# Y = 0
# Z = -cos(theta)
#
#
# State 2:
#
# exp[-i pi X / 4] |1>
#
# Bloch vector:
#
# X = 0
# Y = +1
# Z = 0
#
# ============================================================

theta = 0.33 * np.pi

BLOCH_STATE1 = np.array([
    np.sin(theta),
    0.0,
    -np.cos(theta)
])

BLOCH_STATE2 = np.array([
    0.0,
    1.0,
    0.0
])

AXES = {
    1: "X",
    2: "Y",
    3: "Z"
}


# ============================================================
# INFER RANDOM PAULI MEASUREMENT BASIS
#
# Every randomized setting has one Pauli measurement axis
# per ion.
#
# At t=0 we know the initial state.
#
# Therefore the measured expectation identifies whether the
# ion was measured in X, Y or Z.
#
# ============================================================

def infer_bases(state1, state2):

    bases = np.zeros(
        (N_SETTINGS, N),
        dtype=np.int8
    )

    errors = []

    for r in range(N_SETTINGS):

        # ----------------------------------------------------
        # t = 0
        # ----------------------------------------------------

        m1 = shots_to_pm1(
            state1[r, 0]
        ).mean(axis=0)

        m2 = shots_to_pm1(
            state2[r, 0]
        ).mean(axis=0)

        for q in range(N):

            candidates = []

            for axis in (1, 2, 3):

                expected1 = BLOCH_STATE1[axis - 1]
                expected2 = BLOCH_STATE2[axis - 1]

                error = (
                    (m1[q] - expected1) ** 2
                    +
                    (m2[q] - expected2) ** 2
                )

                candidates.append(
                    (error, axis)
                )

            _, best_axis = min(
                candidates,
                key=lambda x: x[0]
            )

            bases[r, q] = best_axis

            errors.append(
                min(
                    x[0]
                    for x in candidates
                )
            )

    print()
    print("=" * 70)
    print("MEASUREMENT BASIS RECONSTRUCTION")
    print("=" * 70)

    print(
        "mean basis MSE:",
        np.mean(errors)
    )

    print(
        "X:",
        np.sum(bases == 1),
        "Y:",
        np.sum(bases == 2),
        "Z:",
        np.sum(bases == 3)
    )

    print()

    # Validate against state-1 t=0.
    validation_errors = []

    for r in range(N_SETTINGS):

        measured = shots_to_pm1(
            state1[r, 0]
        ).mean(axis=0)

        predicted = np.array([
            BLOCH_STATE1[
                bases[r, q] - 1
            ]
            for q in range(N)
        ])

        validation_errors.append(
            np.mean(
                (measured - predicted) ** 2
            )
        )

    print(
        "state-1 t=0 validation MSE:",
        np.mean(validation_errors)
    )

    return bases


# ============================================================
# HAMILTONIAN BASIS
#
# EXACTLY 100 PARAMETERS
#
# 10 Bz
# 45 Jxx
# 45 Jyy
# ============================================================

def make_hamiltonian_basis():

    terms = []
    labels = []

    # --------------------------------------------------------
    # B_i Z_i
    # --------------------------------------------------------

    for i in range(N):

        p = [0] * N

        p[i] = 3

        terms.append(tuple(p))

        labels.append(
            f"B[{i+1}]"
        )

    # --------------------------------------------------------
    # Jxx X_i X_j
    # --------------------------------------------------------

    for i in range(N):

        for j in range(i + 1, N):

            p = [0] * N

            p[i] = 1
            p[j] = 1

            terms.append(tuple(p))

            labels.append(
                f"Jxx[{i+1},{j+1}]"
            )

    # --------------------------------------------------------
    # Jyy Y_i Y_j
    # --------------------------------------------------------

    for i in range(N):

        for j in range(i + 1, N):

            p = [0] * N

            p[i] = 2
            p[j] = 2

            terms.append(tuple(p))

            labels.append(
                f"Jyy[{i+1},{j+1}]"
            )

    return terms, labels


# ============================================================
# OBSERVABLE BASIS
#
# We need:
#
# all 1-body Pauli operators
# all 2-body Pauli operators
#
# 3N + 9*N*(N-1)/2 = 435
#
# Exactly as described in the paper.
# ============================================================

def make_observables():

    observables = []

    # one body

    for i in range(N):

        for a in (1, 2, 3):

            p = [0] * N

            p[i] = a

            observables.append(
                tuple(p)
            )

    # two body

    for i in range(N):

        for j in range(i + 1, N):

            for a in (1, 2, 3):

                for b in (1, 2, 3):

                    p = [0] * N

                    p[i] = a
                    p[j] = b

                    observables.append(
                        tuple(p)
                    )

    return observables


# ============================================================
# CORRELATOR ACCUMULATION
#
# For each randomized measurement setting we know:
#
#   measurement axis on each ion
#
# If a Pauli string P is compatible with that setting,
# its expectation value is simply the product of the
# corresponding +/-1 measurement outcomes.
#
# We average over all compatible settings.
#
# We calculate all one-, two-, and three-body correlators.
# ============================================================

def build_correlator_traces(
    data,
    bases
):

    # traces[time][pauli] =
    # expectation estimate

    traces = []

    for time_index in range(4):

        sums = {}
        counts = {}

        for r in range(N_SETTINGS):

            values = data[
                r,
                time_index
            ]

            pm = shots_to_pm1(
                values
            )

            axis = bases[r]

            # ------------------------------------------------
            # ONE BODY
            # ------------------------------------------------

            for i in range(N):

                p = [0] * N

                p[i] = int(axis[i])

                p = tuple(p)

                value = np.mean(
                    pm[:, i]
                )

                sums[p] = (
                    sums.get(p, 0.0)
                    + value
                )

                counts[p] = (
                    counts.get(p, 0)
                    + 1
                )

            # ------------------------------------------------
            # TWO BODY
            # ------------------------------------------------

            for i in range(N):

                for j in range(i + 1, N):

                    p = [0] * N

                    p[i] = int(axis[i])
                    p[j] = int(axis[j])

                    p = tuple(p)

                    value = np.mean(
                        pm[:, i]
                        * pm[:, j]
                    )

                    sums[p] = (
                        sums.get(p, 0.0)
                        + value
                    )

                    counts[p] = (
                        counts.get(p, 0)
                        + 1
                    )

            # ------------------------------------------------
            # THREE BODY
            # ------------------------------------------------

            for i in range(N):

                for j in range(i + 1, N):

                    for k in range(j + 1, N):

                        p = [0] * N

                        p[i] = int(axis[i])
                        p[j] = int(axis[j])
                        p[k] = int(axis[k])

                        p = tuple(p)

                        value = np.mean(
                            pm[:, i]
                            * pm[:, j]
                            * pm[:, k]
                        )

                        sums[p] = (
                            sums.get(p, 0.0)
                            + value
                        )

                        counts[p] = (
                            counts.get(p, 0)
                            + 1
                        )

        trace = {}

        for p in sums:

            trace[p] = (
                sums[p]
                /
                counts[p]
            )

        traces.append(trace)

        print(
            f"time {TIME_US[time_index]:.0f} us: "
            f"{len(trace)} Pauli traces"
        )

    return traces


# ============================================================
# BUILD THE INTEGRAL LEARNING SYSTEM
#
# Paper:
#
# b_k = <P_k>_T - <P_k>_0
#
# M_km =
#
# integral < i [h_m, P_k] > dt
#
# Then:
#
# M c = b
#
# ============================================================

def build_system(
    trace_sets,
    h_terms,
    observables
):

    rows = []
    rhs = []

    skipped = 0

    for state_index, traces in enumerate(
        trace_sets
    ):

        print()
        print(
            "Building equations for state",
            state_index + 1
        )

        for p in observables:

            # ------------------------------------------------
            # Observable trace
            # ------------------------------------------------

            if any(
                p not in trace
                for trace in traces
            ):
                skipped += 1
                continue

            p_trace = np.array([
                trace[p]
                for trace in traces
            ])

            b = (
                p_trace[-1]
                -
                p_trace[0]
            )

            row = []

            valid = True

            for h in h_terms:

                coefficient, q = (
                    i_commutator(h, p)
                )

                if q is None:

                    row.append(0.0)

                    continue

                # q should be <= 3 body
                # for this Hamiltonian ansatz.

                if any(
                    q not in trace
                    for trace in traces
                ):

                    valid = False

                    break

                q_trace = np.array([
                    trace[q]
                    for trace in traces
                ])

                integral = np.trapezoid(
                    q_trace,
                    TIME_S
                )

                row.append(
                    coefficient
                    * integral
                )

            if not valid:

                skipped += 1

                continue

            rows.append(row)
            rhs.append(b)

    M = np.asarray(
        rows,
        dtype=float
    )

    b = np.asarray(
        rhs,
        dtype=float
    )

    print()
    print("=" * 70)
    print("LINEAR HAMILTONIAN-LEARNING SYSTEM")
    print("=" * 70)

    print(
        "M shape:",
        M.shape
    )

    print(
        "b shape:",
        b.shape
    )

    rank = np.linalg.matrix_rank(
        M
    )

    print(
        "rank:",
        rank
    )

    print(
        "unknown Hamiltonian parameters:",
        M.shape[1]
    )

    print(
        "skipped equations:",
        skipped
    )

    return M, b


# ============================================================
# SOLVE
# ============================================================

def solve_hamiltonian(
    M,
    b,
    labels
):

    print()
    print("=" * 70)
    print("SOLVING FOR HAMILTONIAN")
    print("=" * 70)

    c, residuals, rank, singular_values = (
        np.linalg.lstsq(
            M,
            b,
            rcond=1e-10
        )
    )

    prediction = M @ c

    residual = (
        np.linalg.norm(
            prediction - b
        )
    )

    relative_residual = (
        residual
        /
        max(
            np.linalg.norm(b),
            1e-15
        )
    )

    print()
    print(
        "rank:",
        rank
    )

    print(
        "residual norm:",
        residual
    )

    print(
        "relative residual:",
        relative_residual
    )

    print()
    print("=" * 70)
    print("████████████████████████████████████████")
    print("        LEARNED HAMILTONIAN")
    print("████████████████████████████████████████")
    print("=" * 70)

    for label, value in zip(
        labels,
        c
    ):

        print(
            f"{label:18s} "
            f"{value:+12.4f} rad/s"
        )

    return c, residual, relative_residual


# ============================================================
# SAVE HAMILTONIAN
# ============================================================

def save_results(
    coefficients,
    labels,
    residual,
    relative_residual
):

    np.savez(
        RESULTS / "hamiltonian_10.npz",
        coefficients=coefficients,
        labels=np.asarray(labels),
        residual=residual,
        relative_residual=relative_residual
    )

    txt_path = (
        RESULTS /
        "hamiltonian_10.txt"
    )

    with open(
        txt_path,
        "w"
    ) as f:

        f.write(
            "Q-LEARN\n"
        )

        f.write(
            "REAL EXPERIMENTAL 10-ION "
            "HAMILTONIAN\n\n"
        )

        f.write(
            "H = sum_i B_i Z_i "
            "+ sum_i<j Jxx_ij XiXj "
            "+ sum_i<j Jyy_ij YiYj\n\n"
        )

        for label, value in zip(
            labels,
            coefficients
        ):

            f.write(
                f"{label:18s} "
                f"{value:+.8f} rad/s\n"
            )

        f.write(
            "\nResidual norm = "
            f"{residual}\n"
        )

        f.write(
            "Relative residual = "
            f"{relative_residual}\n"
        )

    print()
    print(
        "Saved:",
        txt_path
    )


# ============================================================
# PLOT J MATRICES
# ============================================================

def save_plots(coefficients):

    B = coefficients[:N]

    n_pairs = N * (N - 1) // 2

    Jxx_values = coefficients[
        N:
        N + n_pairs
    ]

    Jyy_values = coefficients[
        N + n_pairs:
    ]

    Jxx = np.zeros(
        (N, N)
    )

    Jyy = np.zeros(
        (N, N)
    )

    index = 0

    for i in range(N):

        for j in range(i + 1, N):

            Jxx[i, j] = Jxx_values[index]
            Jxx[j, i] = Jxx_values[index]

            Jyy[i, j] = Jyy_values[index]
            Jyy[j, i] = Jyy_values[index]

            index += 1

    # --------------------------------------------------------
    # XX
    # --------------------------------------------------------

    plt.figure(
        figsize=(7, 6)
    )

    plt.imshow(
        Jxx,
        aspect="auto"
    )

    plt.colorbar(
        label="Jxx (rad/s)"
    )

    plt.title(
        "Learned $J^{xx}_{ij}$"
    )

    plt.xlabel("Ion j")
    plt.ylabel("Ion i")

    plt.tight_layout()

    plt.savefig(
        RESULTS / "Jxx_10.png",
        dpi=180
    )

    plt.close()

    # --------------------------------------------------------
    # YY
    # --------------------------------------------------------

    plt.figure(
        figsize=(7, 6)
    )

    plt.imshow(
        Jyy,
        aspect="auto"
    )

    plt.colorbar(
        label="Jyy (rad/s)"
    )

    plt.title(
        "Learned $J^{yy}_{ij}$"
    )

    plt.xlabel("Ion j")
    plt.ylabel("Ion i")

    plt.tight_layout()

    plt.savefig(
        RESULTS / "Jyy_10.png",
        dpi=180
    )

    plt.close()

    # --------------------------------------------------------
    # Effective XY coupling
    #
    # If Jxx ≈ Jyy ≈ J/2:
    #
    # J = Jxx + Jyy
    #
    # because
    #
    # J/2(XX+YY)
    # --------------------------------------------------------

    Jxy = Jxx + Jyy

    plt.figure(
        figsize=(7, 6)
    )

    plt.imshow(
        Jxy,
        aspect="auto"
    )

    plt.colorbar(
        label="JXY (rad/s)"
    )

    plt.title(
        "Learned Effective XY Coupling"
    )

    plt.xlabel("Ion j")
    plt.ylabel("Ion i")

    plt.tight_layout()

    plt.savefig(
        RESULTS / "JXY_10.png",
        dpi=180
    )

    plt.close()

    # --------------------------------------------------------
    # B field
    # --------------------------------------------------------

    plt.figure(
        figsize=(9, 4)
    )

    plt.bar(
        np.arange(1, N + 1),
        B
    )

    plt.xlabel(
        "Ion"
    )

    plt.ylabel(
        "$B_i$ (rad/s)"
    )

    plt.title(
        "Learned Local $Z$ Fields"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS / "Bz_10.png",
        dpi=180
    )

    plt.close()

    print()
    print(
        "Saved Hamiltonian plots:"
    )

    print(
        RESULTS / "Jxx_10.png"
    )

    print(
        RESULTS / "Jyy_10.png"
    )

    print(
        RESULTS / "JXY_10.png"
    )

    print(
        RESULTS / "Bz_10.png"
    )

    # --------------------------------------------------------
    # Physical summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("PHYSICAL SUMMARY")
    print("=" * 70)

    print(
        "B field range:",
        B.min(),
        "to",
        B.max(),
        "rad/s"
    )

    print(
        "mean |Jxx|:",
        np.mean(
            np.abs(Jxx_values)
        ),
        "rad/s"
    )

    print(
        "mean |Jyy|:",
        np.mean(
            np.abs(Jyy_values)
        ),
        "rad/s"
    )

    print(
        "mean |Jxx-Jyy|:",
        np.mean(
            np.abs(
                Jxx_values
                -
                Jyy_values
            )
        ),
        "rad/s"
    )

    nearest = []

    for i in range(N - 1):

        nearest.append(
            Jxy[i, i + 1]
        )

    print(
        "nearest-neighbour effective J:",
        np.mean(nearest),
        "rad/s"
    )

    print(
        "nearest-neighbour values:",
        np.round(
            nearest,
            2
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("Q-LEARN — REAL 10-ION HAMILTONIAN LEARNING")
    print("=" * 70)
    print()

    if not ZIP_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{ZIP_PATH}"
        )

    # --------------------------------------------------------
    # Load REAL experimental data
    # --------------------------------------------------------

    with zipfile.ZipFile(
        ZIP_PATH,
        "r"
    ) as z:

        state1 = load_state(
            z,
            "state1"
        )

        state2 = load_state(
            z,
            "state2"
        )

    # --------------------------------------------------------
    # Infer randomized Pauli measurement axes
    # --------------------------------------------------------

    bases = infer_bases(
        state1,
        state2
    )

    np.save(
        RESULTS / "inferred_pauli_bases_10.npy",
        bases
    )

    # --------------------------------------------------------
    # Hamiltonian basis
    # --------------------------------------------------------

    h_terms, labels = (
        make_hamiltonian_basis()
    )

    print()
    print(
        "Hamiltonian parameters:",
        len(h_terms)
    )

    # --------------------------------------------------------
    # Observable basis
    # --------------------------------------------------------

    observables = (
        make_observables()
    )

    print(
        "Observable equations:",
        len(observables)
    )

    # --------------------------------------------------------
    # Correlators
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("EXTRACTING EXPERIMENTAL PAULI CORRELATORS")
    print("=" * 70)

    traces1 = build_correlator_traces(
        state1,
        bases
    )

    traces2 = build_correlator_traces(
        state2,
        bases
    )

    # --------------------------------------------------------
    # Build M c = b
    # --------------------------------------------------------

    M, b = build_system(
        trace_sets=[
            traces1,
            traces2
        ],
        h_terms=h_terms,
        observables=observables
    )

    # --------------------------------------------------------
    # Solve
    # --------------------------------------------------------

    coefficients, residual, relative = (
        solve_hamiltonian(
            M,
            b,
            labels
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_results(
        coefficients,
        labels,
        residual,
        relative
    )

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    save_plots(
        coefficients
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("████████████████████████████████████████")
    print("        HAMILTONIAN FOUND")
    print("████████████████████████████████████████")
    print("=" * 70)
    print()

    print(
        "HAMILTONIAN FILE:"
    )

    print(
        RESULTS /
        "hamiltonian_10.txt"
    )

    print()

    print(
        "You now have:"
    )

    print(
        "  10 B_i coefficients"
    )

    print(
        "  45 Jxx_ij coefficients"
    )

    print(
        "  45 Jyy_ij coefficients"
    )

    print(
        "  = 100 learned Hamiltonian parameters"
    )

    print()


if __name__ == "__main__":
    main()
