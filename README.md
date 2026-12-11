# Tabular Matrix Problems via Pseudoinverse Estimation

**Tabular Matrix Problems via Pseudoinverse Estimation (TMPinv)** estimates the cells of a table, such as an allocation problem, a transaction matrix or an input–output table, from its row and column totals, known cells and bounds: a structured least-squares problem that is usually underdetermined and may be inconsistent.

Based on the [Convex Least Squares Programming (CLSP)](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming") framework, TMPinv (1) builds a canonical constraint form and applies a pseudoinverse-based projection, then (2) selects, among the equally well-fitting tables, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense. Bounds on the cells (e.g. non-negativity, upper limits or fixed cells) are enforced exactly; the totals and known values are fitted in least squares ([How TMPinv Works](#how-tmpinv-works)).

Large tables can be estimated block by block (reduced models), and all calculations are performed in numpy.float64 precision.

The method is described in Bolotov (2025), see [Bibliography](#bibliography). Release notes are in [CHANGELOG.md](https://github.com/econcz/pytmpinv/blob/main/CHANGELOG.md).

The same estimator is available in R ([rtmpinv](https://cran.r-project.org/package=rtmpinv) 3.1.0, which implements the methodology of pytmpinv 5.1.0), Julia ([TMPinv.jl](https://github.com/econcz/TMPinv.jl) 1.0.0, a port of rtmpinv), MATLAB ([mtmpinv](https://github.com/econcz/mtmpinv) 1.1.2, which needs the Optimization Toolbox only for α < 1, and [mtmpinvl2](https://github.com/econcz/mtmpinvl2) 1.1.2 for α = 1 without it) and Stata ([`tmpinv`](https://github.com/econcz/stata-tmpinv) 2.1.0, which calls pytmpinv, and [`tmpinvl2`](https://github.com/econcz/stata-tmpinvl2) 2.1.0, a Mata port for α = 1). They follow the same methodology, and their READMEs and help files contain similar examples with their output (examples with random data differ by the random-number generator).

## Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [How TMPinv Works](#how-tmpinv-works): [In Plain Terms](#in-plain-terms), [Problem Types](#problem-types), [The Canonical Form](#the-canonical-form), [The Estimator](#the-estimator) ([Bounds](#bounds), [Step 2](#step-2)), [Zero Diagonal and Symmetry](#zero-diagonal-and-symmetry), [Reduced Models](#reduced-block-wise-models), [`replace_value`](#replace_value)
- [Examples](#examples):
  [1. Input-Output-Type Table](#1-an-input-output-type-table-with-x--0-and-known-cells),
  [2. Zero Diagonal](#2-a-zero-diagonal-soft-rows-vs-exact-zeros),
  [3. Inconsistent Totals](#3-inconsistent-totals-ρ-residual-and-status),
  [4. Reduced Models](#4-reduced-block-wise-models),
  [5. Reading the Results](#5-reading-the-results-and-diagnostics),
  [6. `replace_value`](#6-replace_value-and-replaced)
- [User Reference](#user-reference): [TMPinv Parameters](#tmpinv-parameters), [CLSP Parameters](#clsp-parameters), [Returns](#returns)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [Citing](#citing) · [Acknowledgements](#acknowledgements) · [Bibliography](#bibliography) · [License](#license)

## Installation

```bash
pip install pytmpinv
```

The package requires Python ≥ 3.11 (tested on Python 3.11, 3.12 and 3.13).

- **Dependencies.** numpy and [pyclsp](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming") ≥ 5.1.0 (installed automatically, together with scipy, cvxpy and the solvers ECOS, OSQP, SCS and CLARABEL); numpy ≥ 2.0 is the minimum of cvxpy 1.8.1.
- **NumPy on macOS.** The NumPy 2.0 and 2.1 wheels issue spurious *RuntimeWarning*s in ordinary matrix products (see the [pyclsp README](https://pypi.org/project/pyclsp/)); upgrade NumPy (2.4.6 and 2.5.5 do not issue them) if they appear.

## Quick Start

A 3 × 3 table with known row and column totals, estimated without bounds, with x ≥ 0, with cell-specific bounds and with upper bounds that the totals cannot meet:

```python
import numpy as np
from tmpinv import tmpinv

b_row = np.array([1, 10, 10])  # row sums
b_col = np.array([1, 10, 10])  # column sums
lohi = [(0, None)] * 9  # x ≥ 0 for all cells,
lohi[4] = (0, 4.5)  # x_22 ≤ 4.5,
lohi[8] = (5, 5)  # x_33 = 5 (a fixed cell)
for label, bounds in [("unbounded      ", None),
                      ("bounds=(0, None)", (0, None)),
                      ("cell-specific  ", lohi),
                      # infeasible with the totals
                      ("bounds=(0, 4.6)", (0, 4.6))]:
    result = tmpinv(b_row=b_row, b_col=b_col, bounds=bounds)
    model = result.model
    print(f"{label}: step1 = {model.status['step1']}, rho = {model.rho:.4f}, "
          f"residual = {model.residual:.4f}")
    print(np.round(result.x, 4))
    print("  row sums:", np.round(result.x.sum(axis=1), 4),
          "column sums:", np.round(result.x.sum(axis=0), 4))
```

Output:

```text
unbounded      : step1 = converged, rho = 0.0000, residual = 0.0000
[[-1.6667  1.3333  1.3333]
 [ 1.3333  4.3333  4.3333]
 [ 1.3333  4.3333  4.3333]]
  row sums: [ 1. 10. 10.] column sums: [ 1. 10. 10.]
bounds=(0, None): step1 = converged, rho = 0.0000, residual = 0.0000
[[0.   0.5  0.5 ]
 [0.5  4.75 4.75]
 [0.5  4.75 4.75]]
  row sums: [ 1. 10. 10.] column sums: [ 1. 10. 10.]
cell-specific  : step1 = converged, rho = 0.0000, residual = 0.0000
[[0.   0.75 0.25]
 [0.75 4.5  4.75]
 [0.25 4.75 5.  ]]
  row sums: [ 1. 10. 10.] column sums: [ 1. 10. 10.]
bounds=(0, 4.6): step1 = converged, rho = 0.4899, residual = 0.4899
[[0.  0.6 0.6]
 [0.6 4.6 4.6]
 [0.6 4.6 4.6]]
  row sums: [1.2 9.8 9.8] column sums: [1.2 9.8 9.8]
```

Look first at `status["step1"]` and ρ (`model.rho`): ρ ≈ 0 means that the totals are reproduced, and ρ > 0 is the size of the unavoidable misfit.

- **Unbounded.** The minimum-norm estimate has a negative cell (x_11 = −1.6667).
- **`bounds=(0, None)`.** x_11 is held at its bound 0, and the other cells are re-estimated, so that the totals are still met exactly.
- **Cell-specific bounds.** They hold exactly as well (x_22 = 4.5 at its upper bound, x_33 = 5 fixed).
- **`bounds=(0, 4.6)`.** No table meets the totals: rows 2 and 3 must sum to 20, but column 1 contributes at most 1 and their other four cells at most 4 · 4.6 = 18.4. The bounds still hold exactly, and the totals are fitted in least squares with the smallest attainable residual ρ = 0.4899.

## How TMPinv Works

### In Plain Terms

A tabular matrix problem asks for the cells of a table X ∈ ℝ^{m×p} when only some aggregate information is known: the row totals, the column totals and, possibly, some cells. The problem is usually underdetermined (there are more cells than totals) and, if the totals come from different sources, inconsistent (the row totals and the column totals do not add up to the same grand total).

`tmpinv()` writes the problem as an allocation problem (AP (TM)) of CLSP, `CLSP().solve(problem="ap", ...)`, and returns the estimated table together with the fitted CLSP object(s). CLSP solves it in two steps:

1. **Step 1** computes the minimum-norm least-squares solution with a pseudoinverse. If `bounds` on the cells are set, the bounded least-squares problem is solved instead (bounded-variable least squares, an active-set method that moves cells to and from their bounds; see [Bounds](#bounds)).
2. **Step 2** keeps the best achievable fit of Step 1 fixed and, among all tables that attain it, chooses the one closest to the unbounded Step 1 estimate in a Lasso (L1), Ridge (L2) or Elastic Net sense, subject to the bounds ([Step 2](#step-2)). With the default α = 1 (Ridge), this is the minimum-norm (bounded) least-squares table (for `Z` = I).

The totals and the known values are fitted in least squares; only the bounds are exact ([The Estimator](#the-estimator)).

### Problem Types

TMPinv covers the following variants of the problem, which can be combined:

- **Row and column totals** (`b_row`, `b_col`): the sums of the rows and of the columns of X, both required (at least 2 entries each).
- **Grouped totals** (`i`, `j`): each entry of `b_row` is the sum of `i` consecutive rows, each entry of `b_col` the sum of `j` consecutive columns, so that m = `len(b_row)`·`i` and p = `len(b_col)`·`j`.
- **Known values** (`M`, `b_val`): model rows on the cells (least-squares rows), typically the selection of known cells (rows of an identity matrix) with their values in `b_val`.
- **Inequality totals** (`S`): a total can be a "≤" or "≥" condition instead of an equality (a diagonal sign matrix, signed slacks).
- **Bounds** (`bounds`): lower and/or upper bounds on all cells or on each cell, e.g. non-negativity `(0, None)`; lo = hi fixes a cell.
- **Zero diagonal** (`zero_diagonal`) and **symmetry** (`symmetric`): see [Zero Diagonal and Symmetry](#zero-diagonal-and-symmetry).
- **Reduced (block-wise) models** (`reduced`): a large table is estimated by repeated sweeps over smaller problems on contiguous blocks ([Reduced Models](#reduced-block-wise-models)).

### The Canonical Form

```text
A z = b,      A = [ C  S ]      z = [ x ]      b = [ b_row ]
                  [ M  0 ]          [ y ]          [ b_col ]
                                                   [ b_val ]
```

- x ∈ ℝ^{m·p} is X stored row by row (`x[k]` is the cell (k // p, k % p)), returned as the m × p matrix `result.x`;
- `C` are the constraint rows built by CLSP from m, p, `i` and `j`: `len(b_row)` row-sum rows followed by `len(b_col)` column-sum rows;
- `S` (optional) holds the coefficients of the slacks y of the totals: S_kk = +1 makes total k a "≤" condition and S_kk = −1 a "≥" condition, since the slacks are restricted to y ≥ 0 (`slack_sign=True`, the default when `S` is supplied);
- `M` are the model rows with right-hand side `b_val`, e.g. the known cells; with `zero_diagonal=True`, the rows x_kk = 0 are added to `M` (and the zeros to `b`) by CLSP;
- the bounds lb ≤ x ≤ ub are not rows of `A`: they are constraints of both steps.

The fitted CLSP object is `result.model` (a list of CLSP objects in the reduced model): `model.A` and `model.b` are the canonical system above, and `model.status`, `model.rho` and `model.residual` report the outcome of the fit ([Example 5](#5-reading-the-results-and-diagnostics), [Returns](#returns)).

### The Estimator

CLSP solves the canonical system in the two steps of [In Plain Terms](#in-plain-terms). The properties that matter most in practice:

- **Soft rows, exact bounds.** The totals and the known values are *least-squares rows*. If they are consistent and compatible with the bounds, they are reproduced up to rounding (unless a cutoff `rcond` discards a direction needed to reproduce them, see the next item); otherwise, they are traded off against each other. Only the `bounds` (and the signs of the slacks of `S`) are enforced exactly; a hard-constraint mode is not implemented in CLSP.
- **ρ and `residual`.** ρ (`model.rho`) is the smallest residual norm of the *retained* system under the bounds, i.e. after the singular-value cutoff `rcond`; ρ = 0 means feasibility within this numerical rank, not that the rows hold exactly. `model.residual` = ‖`b` − `A`z‖₂ is the residual norm of the returned estimate on the original rows of `A`; it equals ρ (up to solver accuracy) unless singular values were discarded.
  - **Example.** A cutoff can thus leave a feasible table with ρ > 0 and a positive `residual`: a 4 × 4 table with unit totals and a known unit diagonal gives a residual of 1.4235 with `rcond=0.4`.
- **α.** All values of α attain the same residual ρ and only select among the equally well-fitting tables ([Step 2](#step-2)).
- **Working set.** `model.fixed` reports the final working set of Step 1, i.e. the cells that the active-set method fixed at a bound; it is not the set of cells at a bound.

For the mathematical details of both steps, including the numerical-rank policy (`rcond`) and the verification of Step 2, see the [pyclsp documentation](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming").

#### Bounds

`bounds` are passed to CLSP and enforced exactly in both steps:

- in Step 1 by bounded-variable least squares (BVLS: the Lawson–Hanson active-set method in the bounded form of Stark and Parker, with pseudoinverse subproblems on the free cells), whose result is verified by the Karush–Kuhn–Tucker (KKT) conditions of the bounded least-squares problem; if the active set does not converge, the same problem is solved by `scipy.optimize.lsq_linear(..., method="bvls")` with a *RuntimeWarning*;
- in Step 2 as constraints of the convex program, whose solution is verified and clipped to the bounds.

An out-of-bound cell can therefore not occur in the CLSP estimate. A single pair `(lo, hi)` applies to all cells, a list of m·p pairs to each cell; *None*, *np.nan* and ±*np.inf* denote an unbounded side.

If the totals and known values cannot be met within the bounds, the bounds are kept, and the totals are fitted in least squares: `model.rho` > 0 is then the smallest residual attainable under the bounds ([Quick Start](#quick-start)).

#### Step 2

With `final=True` (the default), CLSP computes the fitted vector w* = `A`_k·zhat of the bounded least-squares problem of Step 1, where `A`_k is `A` with the singular values below the cutoff `rcond` set to zero (the retained system), its residual ρ = ‖`b` − w*‖₂ (`model.rho`), and the table

```text
z* = argmin (1 − α)‖z − zhat0‖₁ + α‖z − zhat0‖₂²
     subject to   A_k z = w*,   lb ≤ x ≤ ub
```

where zhat0 is the unbounded Step 1 estimate (`model.zhat0`), the anchor of Step 2.

- **α selects, ρ stays.** All values of α attain the same residual ρ; α only selects among the equally well-fitting tables. α = 1 (Ridge, the default) gives the unique minimum-norm (bounded) least-squares table (for `Z` = I), α = 0 (Lasso) a table with the smallest L1 deviation from the anchor (not necessarily unique; [Example 3](#3-inconsistent-totals-ρ-residual-and-status)), and 0 < α < 1 the Elastic Net.
- **Active bounds.** Without bounds (and without signed slacks), Step 2 returns the Step 1 estimate for every α.
- **Choice of α.** α must be a single value in [0, 1]; it can be chosen by cross-validation over the model rows with `result.model.cv_alpha()` (pyclsp).

*'optimal'* in `status["final"]` means that Step 2 was solved and verified, not that the totals are met: an inconsistent table is *'optimal'* with ρ > 0 ([Example 3](#3-inconsistent-totals-ρ-residual-and-status)).

### Zero Diagonal and Symmetry

- **`zero_diagonal=True`** adds the soft model rows x_kk = 0, k = 1, …, min(m, p), which CLSP fits in least squares like the totals: if the totals cannot be met with a zero diagonal, the diagonal cells become nonzero. A known value of a diagonal cell in `M` is kept together with its row x_kk = 0, so both are traded off (e.g. 2 × 2 totals of 2 and x₁₁ = 3 give x₁₁ = 1.2).
- **`zero_diagonal="exact"`** instead sets the bounds of the diagonal cells to (0, 0), which makes them exactly zero; the misfit, if any, is then carried by the totals ([Example 2](#2-a-zero-diagonal-soft-rows-vs-exact-zeros)). The bounds of the diagonal cells must admit 0.

- **`symmetric=True`** returns the symmetric table 0.5·(x + xᵀ) and requires m = p. The symmetrization is applied to `result.x` only (not to `result.model`) and after the fit:
  - the totals of a symmetric table are reproduced if `b_row` = `b_col`;
  - the bounds are preserved if they are symmetric (the bounds of the cells (k, l) and (l, k) are equal);
  - a known cell is preserved if its mirror cell is known with the same value.

For symmetry in the model itself, add symmetry rows x_kl − x_lk = 0 to `M` (with zeros in `b_val`) in a full-model solve.

### Reduced (Block-Wise) Models

With `reduced=(r, c)`, the table is split into contiguous blocks of at most (r − 1) × (c − 1) cells, and the full problem is solved by block-coordinate (Gauss–Seidel) sweeps: in each sweep, every block is fitted in turn by CLSP as an AP (TM) problem with the other blocks fixed at their current values:

- the row (column) totals of a block are the entries of `b_row` (`b_col`) minus the current sums of the other blocks' cells in these rows (columns), so that the blocks are linked through the totals of the full table;
- the known values, the `bounds` and an exact zero diagonal are mapped to the blocks, and the options of `CLSP.solve()` are passed to every block fit. `M` must consist of rows of the identity matrix. Repeated rows on the same cell (e.g. a known diagonal cell and x_kk = 0) are passed to the block of the cell as separate rows with their own values, as in the full model, and their mean is used only for the start; with `zero_diagonal=True`, the zero diagonal is added as known zeros;
- the sweeps start from the minimum-norm table of the totals, with the known values inserted and clipped to the bounds, and stop when the change of every cell between two sweeps is at most `tolerance` times its own scale, the larger of |x_ij| and the terms |b_k| + Σ |x| of its smallest row, column or known value, plus a rounding floor 30·eps·max(‖b‖₂, max |x|) (b: the totals and the known values), or after `sweep_limit` sweeps (default *100*) with a *RuntimeWarning*. A tolerance of the largest cell, `tolerance` · max |x| (until version 5.0.1), stopped the 4 × 4 table diag(10⁸, 1, 1, 1), with its diagonal known and `reduced=(3, 3)`, after 22 sweeps at 0.40 on the diagonal instead of 1, while the unit cells still moved by 0.3 per sweep;
- while the last three sweeps contract steadily by a factor q (0.5 ≤ q < 1), a change within tolerance can still leave a distance of about q/(1 − q) times it to the fit, so that the change times q/(1 − q) must meet the rule; the table is then extrapolated along the last sweep by q/(1 − q) (clipped to the bounds), the extrapolation is undone if the next sweep changes the table more than the last one did, and the sweep from it does not end the sweeps;
- `S` is ignored (with a *UserWarning*), and grouped totals (`i`, `j` > 1) are not supported.

**What the sweeps converge to.**

- **Condition.** With `r` = 1, and if every block keeps the nonzero singular directions needed for its least-squares update (as the default cutoff does, which removes only numerically negligible singular values), each block fit minimizes the full least-squares objective (totals and known values) over the cells of the block.
- **Limit.** The sweeps are then block coordinate descent on a convex problem and converge toward a least-squares fit of the full problem, which reproduces consistent totals within the bounds ([Example 4](#4-reduced-block-wise-models)); the returned table is the last sweep, i.e. this fit up to the stopping rule.
- **Not the minimum-norm fit.** If the full problem has several least-squares solutions (the usual case), the sweeps reach one of them, not necessarily the minimum-norm (Step 2) solution of the full model.
- **Blockwise cutoff.** A cutoff `rcond` is applied to each block separately, so that the sweeps then fit another objective than the full model with the same cutoff, and the result depends on the partition (a counterexample is in [Limitations](#limitations)).

**Residual-sign refinement.** With one block, the reduced model equals the full model for every `r`. With more than one block, `r` > 1 raises a *TMPinvInputError*.

The reason: every block fit would build its residual slacks `Q` from the residuals of its own model rows, given the current values of the other blocks, so that the objective would change between the block updates and the sweeps would not minimize a common objective. A 4 × 4 table with unit totals, a known unit diagonal and x ≥ 0, whose only solution is the identity, gave 0.625 on the diagonal with every block *'optimal'*.

**Cost and number of sweeps.** A sweep costs one CLSP fit per block, i.e. an SVD of a (r − 1 + c − 1 + k_block) × (r − 1)(c − 1) matrix instead of one of the full (m + p + k) × m·p matrix.

The number of sweeps (`result.sweeps`) depends on the problem (a few to a few dozen in the examples). The tolerances scale with the cells, the totals and the known values, so that the units of the table hardly change it (the 4 × 4 table above takes 27 sweeps in units of 10⁻⁹, 1 and 10⁶). `result.model` holds the block fits of the last sweep.

**Check.** When the sweeps stop, every total and known value of the table is compared with its tolerance, sqrt(`tolerance`) times its terms (as the row check of CLSP) plus 4 times the tolerances of the stopping rule of its cells. If one is unmet while the row and column totals agree (their sums differ by at most the smallest tolerance of a total), a *RuntimeWarning* is issued: known values or bounds conflict with the totals, or the sweeps stopped far from the fit. Totals that disagree cannot be met by any table, and their least-squares fit, as in the full model, is not warned about.

`result.converged` is *True* if the sweeps met the stopping rule, every block fit of the last sweep converged and no cell was replaced; it does not cover the totals and known values (an inconsistent table also converges). `result.check` holds the stopping criterion of the last sweep, `"change"` (the largest change of a cell in units of its tolerance, times q/(1 − q) of a slow contraction), and `"residual"`, the largest residual of a total or known value of `result.x` in units of its tolerance (≤ 1: met).

**Symmetry.** `symmetric=True` averages the table after the sweeps with its transpose: for a symmetric problem (`b_row` = `b_col`, symmetric known values and bounds), the average is again a least-squares fit, but, like the sweeps, not necessarily the one of the full model. `result.check["residual"]` describes the symmetrized table (which can miss a known value whose mirror cell differs, as in the full model), the *RuntimeWarning* of the check the table of the sweeps.

### `replace_value`

Since the bounds are enforced by CLSP, `replace_value` does not replace out-of-bound values of the fit. It applies only to

- the cells of a (full or block) model whose bounded Step 1 did not converge (in the reduced model, a block fit of the last sweep), i.e. `model.status["step1"]` starts with *'not converged'* (both the active-set method and scipy's BVLS failed, and CLSP kept the last feasible point, which is not a verified least-squares solution), and
- the cells that violate their bounds by more than `tolerance` after the symmetrization (`symmetric=True` with asymmetric bounds, [Example 6](#6-replace_value-and-replaced)).

The default *np.nan* marks these cells as missing; *None* keeps the estimate. The replaced cells are reported in the boolean mask `result.replaced` (all *False* for a converged fit), and `result.model` keeps the unreplaced CLSP estimate. In the reduced model, a replaced cell sets `result.converged` to *False* and `result.check["residual"]` to *nan*.

## Examples

Each example is self-contained; the output shown here and in the [Quick Start](#quick-start) was produced with pytmpinv 5.0.1 and pyclsp 5.0.1 (numpy 64-bit floats; the last digits of solver-dependent values may differ across platforms and solver versions).

### 1. An Input-Output-Type Table with x ≥ 0 and Known Cells

A symmetric 8 × 8 table with 40% empty cells is estimated from its totals and 14 known cells (chosen in mirror pairs), with x ≥ 0 and `symmetric=True`, and compared with the same model without bounds.

```python
import numpy as np
from tmpinv import tmpinv

seed = 123456789
rng = np.random.default_rng(seed)

# sample (dataset)
m, p = 8, 8  # matrix dimensions (m x p)
X_true = np.abs(rng.normal(size=(m, p)))  # non-negative X_true
X_true[rng.random((m, p)) < 0.4] = 0.0  # empty cells
X_true = (X_true + X_true.T) / 2.0  # symmetric X_true
# 15% of the cells
idx = rng.choice(m * p, size=int(0.15 * (m * p)), replace=False)
idx = np.unique(np.r_[idx, (idx % p) * p + idx // p])  # with their mirror cells

# model
M = np.eye(m * p)[idx, :]  # unit matrix
b_row = X_true.sum(axis=1)  # row sums (length m)
b_col = X_true.sum(axis=0)  # column sums (length p)
b_val = X_true.reshape(-1, 1)[idx]  # column vector
result = tmpinv(
    M=M, b_row=b_row, b_col=b_col, b_val=b_val,
    bounds=(0, None),  # x ≥ 0, enforced exactly
    symmetric=True,
    alpha=1.0,  # unique, minimum-norm (α = 1)
)

# the same model without bounds
x_free = tmpinv(M=M, b_row=b_row, b_col=b_col, b_val=b_val,
                symmetric=True).x

# results
print("X_hat:")
print(np.round(result.x, 4))
print("min(X_hat)             :", result.x.min())
print("min(X_hat), unbounded  :", np.round(x_free.min(), 4))
print("max |row sums - b_row| :",
      f"{np.max(np.abs(result.x.sum(axis=1) - b_row)):.2e}")
print("max |col sums - b_col| :",
      f"{np.max(np.abs(result.x.sum(axis=0) - b_col)):.2e}")
print("max |known - b_val|    :",
      f"{np.max(np.abs(result.x.reshape(-1, 1)[idx] - b_val)):.2e}")
print("status:", result.model.status["step1"], "/",
      result.model.status["final"], "/", result.model.status["solver"])
print(f"rho = {result.model.rho:.2e}, residual = {result.model.residual:.2e}, "
      f"replaced = {int(result.replaced.sum())}")

x_true = X_true.flatten()
x_hat = result.x.flatten()
ss_res = np.sum((x_true - x_hat) ** 2)
ss_tot = np.sum((x_true - np.mean(x_true)) ** 2)
print(f"R2_user_defined: {1 - ss_res / ss_tot:.4f}")
```

Output:

```text
X_hat:
[[0.3319 0.2447 1.4032 0.5135 0.312  0.5785 0.8737 0.0746]
 [0.2447 0.1575 0.3022 0.4263 0.2087 0.4913 0.2995 0.    ]
 [1.4032 0.3022 0.4468 0.5709 0.     0.636  0.4442 0.8683]
 [0.5135 0.4263 0.5709 0.     0.4775 0.7601 0.5683 0.2561]
 [0.312  0.2087 0.     0.4775 1.7209 0.5426 0.3507 0.0386]
 [0.5785 0.4913 0.636  0.7601 0.5426 0.1372 0.6333 0.3212]
 [0.8737 0.2995 0.4442 0.5683 0.3507 0.6333 0.     0.1294]
 [0.0746 0.     0.8683 0.2561 0.0386 0.3212 0.1294 0.    ]]
min(X_hat)             : 0.0
min(X_hat), unbounded  : -0.1302
max |row sums - b_row| : 1.20e-14
max |col sums - b_col| : 1.24e-14
max |known - b_val|    : 1.05e-15
status: converged / optimal / OSQP
rho = 4.61e-14, residual = 3.43e-14, replaced = 0
R2_user_defined: 0.5683
```

Without bounds, the minimum-norm estimate contains negative cells (−0.1302); with `bounds=(0, None)`, the estimate is non-negative exactly. The totals and the known cells are consistent, so they are reproduced up to rounding (ρ ≈ 0), and the mirror pairs keep the known cells through the symmetrization. With only the totals and 14 known cells for 64 unknowns, the estimate is the minimum-norm non-negative table consistent with this information, not the true table (R² = 0.5683).

### 2. A Zero Diagonal: Soft Rows vs. Exact Zeros

The two modes of `zero_diagonal` ([Zero Diagonal and Symmetry](#zero-diagonal-and-symmetry)) on a 3 × 3 table whose non-negative totals cannot be met with a zero diagonal, and the exact mode on a 5 × 5 trade matrix whose totals can.

```python
import numpy as np
from tmpinv import tmpinv

b_row = np.array([10, 1, 1])  # row sums
b_col = np.array([10, 1, 1])  # column sums
for zero_diagonal in (True, "exact"):
    result = tmpinv(b_row=b_row, b_col=b_col, bounds=(0, None),
                    zero_diagonal=zero_diagonal)
    print(f"zero_diagonal={zero_diagonal!r}: rho = {result.model.rho:.4f}")
    print(np.round(result.x, 4))
    print("  row sums:", np.round(result.x.sum(axis=1), 4),
          "column sums:", np.round(result.x.sum(axis=0), 4))

# AP (TM) 5×5 trade matrix with a zero diagonal and feasible totals
rng = np.random.default_rng(42)
X_true = rng.uniform(0, 2, size=(5, 5)) * (1 - np.eye(5))  # zero diagonal
result = tmpinv(b_row=X_true.sum(axis=1), b_col=X_true.sum(axis=0),
                bounds=(0, None), zero_diagonal="exact")
print("5×5, zero_diagonal='exact': diagonal =", np.diag(result.x),
      f"residual = {result.model.residual:.1e}")
```

Output:

```text
zero_diagonal=True: rho = 5.0596
[[3.2 2.6 2.6]
 [2.6 0.  0. ]
 [2.6 0.  0. ]]
  row sums: [8.4 2.6 2.6] column sums: [8.4 2.6 2.6]
zero_diagonal='exact': rho = 6.5320
[[0.     3.6667 3.6667]
 [3.6667 0.     0.    ]
 [3.6667 0.     0.    ]]
  row sums: [7.3333 3.6667 3.6667] column sums: [7.3333 3.6667 3.6667]
5×5, zero_diagonal='exact': diagonal = [0. 0. 0. 0. 0.] residual = 6.9e-15
```

Row 1 must sum to 10 without x_11, but its other cells lie in columns 2 and 3, which sum to 1 each. `zero_diagonal=True` trades the rows x_kk = 0 off against the totals (x_11 = 3.2); `zero_diagonal="exact"` fixes the diagonal at 0, and the misfit is carried by the totals alone (ρ = 6.5320 > 5.0596). In the 5 × 5 trade matrix, the totals are compatible with a zero diagonal and are met exactly with an exactly zero diagonal.

### 3. Inconsistent Totals: ρ, Residual and Status

Row totals summing to 21 and column totals summing to 22, estimated without bounds and with x ≥ 0 for α = 0, 0.5 and 1, show what ρ, `residual` and `status` report ([Step 2](#step-2)).

```python
import numpy as np
from tmpinv import tmpinv

b_row = np.array([1, 10, 10])  # row sums
b_col = np.array([1, 10, 11])  # column sums
for bounds, alpha in [(None, 1.0), ((0, None), 0.0), ((0, None), 0.5),
                      ((0, None), 1.0)]:
    result = tmpinv(b_row=b_row, b_col=b_col, bounds=bounds, alpha=alpha)
    model = result.model
    print(f"bounds = {bounds}, alpha = {alpha}: "
          f"step1 = {model.status['step1']}, "
          f"final = {model.status['final']}, solver = {model.status['solver']}")
    print(f"  rho = {model.rho:.4f}, residual = {model.residual:.4f}, "
          f"nrmse = {model.nrmse:.4f}")
    print(np.round(result.x, 4))
    print("  row sums:", np.round(result.x.sum(axis=1), 4),
          "column sums:", np.round(result.x.sum(axis=0), 4))
```

Output:

```text
bounds = None, alpha = 1.0: step1 = converged, final = optimal, solver = none (anchor feasible)
  rho = 0.4082, residual = 0.4082, nrmse = 0.0381
[[-1.7222  1.2778  1.6111]
 [ 1.2778  4.2778  4.6111]
 [ 1.2778  4.2778  4.6111]]
  row sums: [ 1.1667 10.1667 10.1667] column sums: [ 0.8333  9.8333 10.8333]
bounds = (0, None), alpha = 0.0: step1 = converged, final = optimal, solver = CLARABEL
  rho = 0.4082, residual = 0.4082, nrmse = 0.0381
[[0.     0.4544 0.7123]
 [0.4167 4.6895 5.0605]
 [0.4167 4.6895 5.0605]]
  row sums: [ 1.1667 10.1667 10.1667] column sums: [ 0.8333  9.8333 10.8333]
bounds = (0, None), alpha = 0.5: step1 = converged, final = optimal, solver = CLARABEL
  rho = 0.4082, residual = 0.4082, nrmse = 0.0381
[[0.     0.4167 0.75  ]
 [0.4167 4.7083 5.0417]
 [0.4167 4.7083 5.0417]]
  row sums: [ 1.1667 10.1667 10.1667] column sums: [ 0.8333  9.8333 10.8333]
bounds = (0, None), alpha = 1.0: step1 = converged, final = optimal, solver = OSQP
  rho = 0.4082, residual = 0.4082, nrmse = 0.0381
[[0.     0.4167 0.75  ]
 [0.4167 4.7083 5.0417]
 [0.4167 4.7083 5.0417]]
  row sums: [ 1.1667 10.1667 10.1667] column sums: [ 0.8333  9.8333 10.8333]
```

The totals cannot both be met, so they are fitted in least squares: ρ = 0.4082 is the smallest attainable residual, with or without x ≥ 0 here, and every α attains it (`residual` = ρ).

- **Status.** Every fit is nevertheless *'optimal'*: the status reports a solved and verified Step 2, not a consistent table.
- **α.** Without bounds, Step 2 does not change the minimum-norm estimate; with x ≥ 0, α selects among the equally well-fitting non-negative tables. The Lasso (α = 0) minimizer is not unique here: many tables attain the smallest L1 distance to the anchor (6.8889, attained also by the Elastic Net and Ridge table), and the solver returns one of them. The printed Lasso table is therefore one possible solution and can differ between pyclsp versions, solvers and platforms; ρ and the L1 distance do not.

### 4. Reduced (Block-Wise) Models

A 40 × 40 trade matrix with a zero diagonal and 20% known cells is estimated as a reduced model of (20, 20), i.e. 3 × 3 blocks of at most 19 × 19 cells ([Reduced Models](#reduced-block-wise-models)), and compared with the full model.

```python
import numpy as np
from tmpinv import tmpinv

seed = 123456789
rng = np.random.default_rng(seed)

# sample (dataset)
m, p = 40, 40  # matrix dimensions (m x p)
X_true = np.abs(rng.normal(size=(m, p)))  # non-negative X_true
X_true = X_true * (1 - np.eye(m, p))  # zero diagonal
# 20% of the cells
idx = rng.choice(m * p, size=int(0.2 * (m * p)), replace=False)

# model
M = np.eye(m * p)[idx, :]  # unit matrix
b_row = X_true.sum(axis=1)  # row sums (length m)
b_col = X_true.sum(axis=0)  # column sums (length p)
b_val = X_true.reshape(-1, 1)[idx]  # column vector
result = tmpinv(
    M=M, b_row=b_row, b_col=b_col, b_val=b_val,
    bounds=(0, None),  # x ≥ 0
    zero_diagonal="exact",  # x_kk = 0 via bounds
    reduced=(20, 20),  # reduced models of (20, 20)
)

# results
print("blocks:", len(result.model),
      "shapes:", sorted({mod.x.shape for mod in result.model}))
print("sweeps:", result.sweeps)
print("step1 :", sorted({mod.status["step1"] for mod in result.model}),
      "final:", sorted({mod.status["final"] for mod in result.model}))
print("min(X_hat) =", result.x.min(),
      " max |diag(X_hat)| =", np.abs(np.diag(result.x)).max())
print("max |known - b_val|:",
      f"{np.max(np.abs(result.x.reshape(-1, 1)[idx] - b_val)):.1e}")
print("max relative error of the totals:",
      format(max(np.max(np.abs(result.x.sum(axis=1) / b_row - 1)),
                 np.max(np.abs(result.x.sum(axis=0) / b_col - 1))), ".1e"))

x_true = X_true.flatten()
x_hat = result.x.flatten()
ss_res = np.sum((x_true - x_hat) ** 2)
ss_tot = np.sum((x_true - np.mean(x_true)) ** 2)
print(f"R2_user_defined: {1 - ss_res / ss_tot:.4f}")

full = tmpinv(M=M, b_row=b_row, b_col=b_col, b_val=b_val, bounds=(0, None),
              zero_diagonal="exact")  # the full model, for comparison
x_full = full.x.flatten()
print("full model: R2_user_defined = "
      f"{1 - np.sum((x_true - x_full) ** 2) / ss_tot:.4f}, "
      f"max |X_hat - X_full| = {np.max(np.abs(result.x - full.x)):.4f}, "
      "‖X_hat‖ / ‖X_full‖ = "
      f"{np.linalg.norm(result.x) / np.linalg.norm(full.x):.4f}")
```

Output:

```text
blocks: 9 shapes: [(2, 2), (2, 19), (19, 2), (19, 19)]
sweeps: 11
step1 : ['converged'] final: ['optimal']
min(X_hat) = 0.0  max |diag(X_hat)| = 0.0
max |known - b_val|: 3.8e-10
max relative error of the totals: 1.2e-11
R2_user_defined: 0.2702
full model: R2_user_defined = 0.2784, max |X_hat - X_full| = 0.2109, ‖X_hat‖ / ‖X_full‖ = 1.0020
```

The table is estimated as 9 blocks (19 + 19 + 2 rows and columns) in 11 sweeps. The bounds (x ≥ 0 and the exact zero diagonal) hold, and the totals and the known values are reproduced up to the convergence tolerance of the sweeps.

- **Fit.** The estimate is a least-squares fit of the full problem, but not the minimum-norm one selected by the full model: it is slightly larger in norm and differs from the full-model estimate by up to 0.21 per cell (R² = 0.2702 vs. 0.2784).
- **Time.** For a table of this size, the reduced model takes about as long as the full model. It pays off for larger tables (for an 80 × 80 table with 16 blocks, 10 sweeps took less than a tenth of the time of the full model) and for tables that are too large for the full model ([Limitations](#limitations)).

### 5. Reading the Results and Diagnostics

A 5 × 5 table with x ≥ 0 and 6 noisy known values (an inconsistent system), followed by the status, the summary and a bootstrap t-test of the CLSP fit (the attributes are listed in [Returns](#returns)).

```python
import numpy as np
from tmpinv import tmpinv

seed = 7
rng = np.random.default_rng(seed)

# sample (dataset)
m, p = 5, 5  # matrix dimensions (m x p)
X_true = rng.uniform(0, 3, size=(m, p))
X_true[rng.random((m, p)) < 0.3] = 0.0  # empty cells
idx = rng.choice(m * p, size=6, replace=False)  # known cells

# model
result = tmpinv(
    M=np.eye(m * p)[idx], b_val=X_true.ravel()[idx] + 0.3 * rng.normal(size=6),
    b_row=X_true.sum(axis=1), b_col=X_true.sum(axis=0),
    bounds=(0, None),
)
model = result.model  # the CLSP object

# results
print("X_hat:")
print(np.round(result.x, 4))
print(f"rho = {model.rho:.4f}, residual = {model.residual:.4f}, "
      f"rank = {model.rank} of {model.A.shape[1]}")
for key in ("step1", "rho", "final", "solver", "retry", "kkt_error",
            "bound_error", "eq_error"):
    val = model.status[key]
    print(f"  {key:<12}", f"{val:.1e}" if isinstance(val, float) else val)
result.summary(display=True)
print("  Bootstrap t-test (NRMSE_partial):")
for kw, val in model.ttest(sample_size=30, seed=seed, partial=True).items():
    print(f"    {kw}: {float(val):.6f}")
```

Output:

```text
X_hat:
[[1.3521 2.6717 2.5319 0.5873 1.3271]
 [1.2003 1.2133 0.     0.4356 1.1753]
 [0.0953 0.1083 0.     1.5354 0.4316]
 [2.2156 2.2286 2.1122 1.4509 2.1906]
 [0.2786 0.2916 1.8986 0.     0.2536]]
rho = 0.2027, residual = 0.2027, rank = 15 of 25
  step1        converged
  rho          bvls
  final        optimal
  solver       OSQP
  retry        None
  kkt_error    5.4e-14
  bound_error  0.0e+00
  eq_error     1.2e-14
Estimator Configuration:
  Generalized inverse:   Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               True
  Regularization (α):           1.0000
  Bounds (x):                 [0, inf]
  Slack sign (S ≥ 0):            False
  Column scaling:                False
  Fixed variables:                   3

Numerical Stability:
  kappaC:                       1.4142
  kappaB:                       1.0698
  kappaA:                       6.7360
  rank:                             15

Goodness of Fit:
  r2_partial:                   0.9938
  nrmse:                        0.0182
  nrmse_partial:                0.0787
  z_lower:        min= 0.000e+00  max=    2.4847  mean=    1.0262  sd=    0.8311
  z_upper:        min= 0.000e+00  max=    2.8587  mean=    1.1807  sd=    0.9562
  x_lower:        min= 0.000e+00  max=    2.4847  mean=    1.0262  sd=    0.8311
  x_upper:        min= 0.000e+00  max=    2.8587  mean=    1.1807  sd=    0.9562
  y_lower:        min=       nan  max=       nan  mean=       nan  sd=       nan
  y_upper:        min=       nan  max=       nan  mean=       nan  sd=       nan
  Bootstrap t-test (NRMSE_partial):
    p_one_left: 0.998400
    p_one_right: 0.001600
    p_two_sided: 0.003199
    nrmse: 0.078688
    mean_null: 0.051109
    std_null: 0.046996
    failures: 0.000000
```

The noisy known values are inconsistent with the totals, so ρ = 0.2027 > 0.

- **Status.** `status` reports a converged bounded Step 1 (`"step1"`, `"kkt_error"`) and a verified Step 2 (`"final"`, `"eq_error"`).
- **Summary.** `summary()` prints the estimator configuration (*Fixed variables*: the 3 cells in the final working set of Step 1, fixed at the bound 0), the condition numbers and the goodness of fit.
- **Diagnostics.** The bootstrap t-test compares the observed NRMSE of the model rows with a resampled null sample; it and the sensitivity bands are heuristic diagnostics ([Limitations](#limitations)).

### 6. `replace_value` and `replaced`

A symmetric 3 × 3 table with an asymmetric cell-specific bound shows when [`replace_value`](#replace_value) applies after the symmetrization.

```python
import numpy as np
from tmpinv import tmpinv

X_true = np.array([[0.0, 2.0, 1.0],
                   [2.0, 0.0, 3.0],
                   [1.0, 3.0, 0.0]])
lohi = [(0, None)] * 9  # x ≥ 0
lohi[1] = (0, 0.1)  # x_12 ≤ 0.1, but not x_21
for replace_value in (np.nan, None):
    result = tmpinv(b_row=X_true.sum(axis=1), b_col=X_true.sum(axis=0),
                    bounds=lohi, symmetric=True, replace_value=replace_value)
    print(f"replace_value = {replace_value}: replaced cells =",
          np.argwhere(result.replaced).tolist())
    print(np.round(result.x, 4))
print("CLSP estimate before the symmetrization (x_12 ≤ 0.1 holds):")
print(np.round(result.model.x, 4))
```

Output:

```text
replace_value = nan: replaced cells = [[0, 1], [1, 0]]
[[1.2833    nan 1.1542]
 [   nan 2.6167 1.8208]
 [1.1542 1.8208 1.025 ]]
replace_value = None: replaced cells = []
[[1.2833 0.5625 1.1542]
 [0.5625 2.6167 1.8208]
 [1.1542 1.8208 1.025 ]]
CLSP estimate before the symmetrization (x_12 ≤ 0.1 holds):
[[1.2833 0.1    1.6167]
 [1.025  2.6167 1.3583]
 [0.6917 2.2833 1.025 ]]
```

The bound x_12 ≤ 0.1 holds in the CLSP estimate (`result.model.x`), but not after the symmetrization, since the mirror cell x_21 is not bounded: the average 0.5625 violates the bound. With the default `replace_value=np.nan`, the two cells are replaced and marked in `result.replaced`; with `replace_value=None`, the symmetric estimate is kept as it is. Symmetric bounds (equal bounds for x_12 and x_21) avoid the conflict.

## User Reference

For the details of the estimator, its configuration options and its implementation, see the [pyclsp module](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming"), on which TMPinv is based, and the docstrings in `tmpinv/tmpinv.py`.

**Condition numbers.** For cross-platform reproducibility, all CLSP implementations use a condition number function based on the singular values above the relative cutoff `cond_tolerance`, i.e. above the absolute threshold `cond_tolerance` · σ_max. The condition numbers do not depend on `rcond`.

```python
from tmpinv import tmpinv
result = tmpinv(bounds, replace_value, tolerance, iteration_limit,
                cond_tolerance, **kwargs)
```

Keyword arguments are recommended. The first five parameters can also be supplied positionally in the order shown. `tmpinv()` normalizes `bounds`, calls `TMPinvSolve()` (`tmpinv.tmpinv.TMPinvSolve`, which builds the CLSP problem(s)) and applies `replace_value`.

### TMPinv Parameters

`S` : *array_like* of shape *(m + p, m + p)*, optional<br>
A diagonal sign slack (surplus) matrix with entries in *{0, ±1}* (a zero-padded subset of ±I; zero columns may be omitted, and an `S` without columns is `S=None`):<br>
-   *0* encodes an equality row (target `b_row` or `b_col`),<br>
-  *1* encodes a ≤ row with a non-negative slack,<br>
- *–1* encodes a ≥ row with a non-negative slack.

The first `m` diagonal entries correspond to row constraints, and the remaining `p` to column constraints; with grouped totals, `S` has `len(b_row)` + `len(b_col)` rows. The conditions are imposed through slacks y ≥ 0 (`slack_sign`, *True* by default when `S` is supplied): a total with S_kk = ±1 is free on its feasible side and remains a least-squares row on its infeasible side. In the reduced model, `S` is ignored.

`M` : *array_like* of shape *(k, m * p)*, optional<br>
A real-valued model matrix with the right-hand side `b_val`: each row is a least-squares row (like the totals) on the table stored row by row (row-major), e.g. the selection of a known cell. In the reduced model, `M` must consist of rows of an identity matrix (known cells; a cell may repeat): arbitrary or non-diagonal model matrices cannot be mapped to reduced blocks.

`b_row` : *array_like* of shape *(m,)*<br>
Right-hand side vector of row totals (of row groups if `i` > 1).

`b_col` : *array_like* of shape *(p,)*<br>
Right-hand side vector of column totals (of column groups if `j` > 1). Both `b_row` and `b_col` must be provided, with at least 2 finite entries each. Each is a vector (also an array of shape (k, 1) or (1, k)); arrays of more dimensions raise a *TMPinvInputError*.

`b_val` : *array_like* of shape *(k,)*<br>
Right-hand side vector of known cell values (finite).

`i` : *int*, default = *1*<br>
Number of rows in a row group: each entry of `b_row` is the sum of `i` consecutive rows, and the table has m = `len(b_row)` · `i` rows. Not supported in the reduced model.

`j` : *int*, default = *1*<br>
Number of columns in a column group: each entry of `b_col` is the sum of `j` consecutive columns, and the table has p = `len(b_col)` · `j` columns. Not supported in the reduced model.

`zero_diagonal` : *bool* or *'exact'*, default = *False*<br>
If *True*, adds the soft model rows x_kk = 0 for the diagonal cells (least-squares rows, traded off against the totals in an inconsistent system). If *'exact'*, sets the bounds of the diagonal cells to (0, 0), which makes them exactly zero; their bounds in `bounds` must admit 0. See [Zero Diagonal and Symmetry](#zero-diagonal-and-symmetry).

`reduced` : *tuple* of *(int, int)*, optional<br>
Dimensions of the reduced problem. If specified, the problem is estimated by block-coordinate sweeps over contiguous submatrices of the original table. For example, `reduced` = *(6, 6)* implies *5×5* data blocks (edge blocks may be smaller). Each dimension must be at least 3. See [Reduced Models](#reduced-block-wise-models).

`sweep_limit` : *int*, default = *100*<br>
Maximum number of block sweeps in the reduced model (ignored in the full model). The sweeps stop when the change of every cell between two sweeps is at most `tolerance` times its own scale plus a rounding floor (times q/(1 − q) while they contract slowly by a factor q; [Reduced Models](#reduced-block-wise-models)); if this is not reached within `sweep_limit` sweeps, a *RuntimeWarning* is issued and the last table is returned (`TMPinvResult.converged` *False*). The number of sweeps performed is `TMPinvResult.sweeps`.

`symmetric` : *bool*, default = *False*<br>
If *True*, enforces symmetry of the estimated table as x = 0.5 * (x + x.T), which requires m = p. Applies to `TMPinvResult.x` only (after the sweeps in the reduced model). For symmetry of `TMPinvResult.model`, add explicit symmetry constraints to `M` in a full-model solve instead of using this flag.

`bounds` : *sequence* of *(low, high)*, optional<br>
Bounds on cell values. If a single tuple *(low, high)* is given, it is applied to all `m` * `p` cells. Example: *(0, None)*. A list of one pair or of `m` * `p` pairs (row-major) is also accepted, as is an array of shape (`m` * `p`, 2). *None*, *np.nan* and ±*np.inf* denote an unbounded side; low = high fixes a cell, and low ≤ high is required. The bounds are enforced exactly by CLSP (see [Bounds](#bounds)); in the reduced model, they are mapped to the blocks.

`replace_value` : *float* or *None*, default = *np.nan*<br>
Replacement value for the cells of a full or block model whose bounded first step did not converge (`model.status["step1"]` starting with *'not converged'*), and for the cells that violate their bounds by more than `tolerance` after the symmetrization. If *None*, no cell is replaced. The replaced cells are marked in `TMPinvResult.replaced`. See [`replace_value`](#replace_value).

`tolerance` : *float*, default = *square root of machine epsilon*<br>
Tolerance passed to CLSP (the bound and KKT tolerances of the bounded first step, the convergence of the refinement for `r` > 1, the bound tolerance of the second-step verification sqrt(`tolerance`)·s_u, s_u = ‖zhat‖_∞ (else ‖zhat0‖_∞)), the tolerance of the bound check of `replace_value` and the tolerances of the stopping rule and the check of the sweeps of the reduced model. *None* is the default.

`iteration_limit` : *int*, default = *50*<br>
Maximum number of passes of the bounded first step (after which scipy's BVLS is used) and of iterations of the refinement loop (`r` > 1) in CLSP.

`slack_sign` : *bool* or *None*, default = *None*<br>
If *True*, the slacks of `S` must be ≥ 0. If *None*, *True* if `S` is supplied, *False* otherwise. Ignored in the reduced model.

`cond_tolerance` : *float* or *None*, default = *None*<br>
Singular-value cutoff for the custom condition number function. If *None*, the implementation uses an internal relative cutoff of `1e-14`.

`m`, `p` : *int*, optional<br>
Accepted and ignored: the dimensions of the table are derived from `b_row`, `b_col`, `i` and `j`.

### CLSP Parameters

The following keyword arguments are passed to `CLSP.solve()` (of every block fit in the reduced model); see the pyclsp documentation for the details.

`r` : *int*, default = *1*<br>
Number of refinement iterations for the pseudoinverse-based estimator (used only with model rows `M`). For `r` > 1, the misfit of the model rows is moved into residual slacks, which changes the estimator. In the reduced model with more than one block, only `r` = 1 is supported (a *TMPinvInputError* otherwise); with one block, the reduced model equals the full model.

`Z` : *np.ndarray* or *None*<br>
A symmetric idempotent matrix (projector) defining the subspace for Bott–Duffin pseudoinversion. If *None*, the identity matrix is used, reducing the Bott–Duffin inverse to the Moore–Penrose case. With `bounds`, `Z` must be diagonal (0/1). In the reduced model, a `Z` would have to conform to every block, so it is of use in the full model only.

`rcond` : *float*, *bool* or *None*, default = *None*<br>
Relative cutoff on the singular values of `A`·`Z`: the singular values σ ≤ `rcond`·σ_max are treated as zero in both steps (`model.rank`, `model.sv_discarded`). If *None* or *False*, the cutoff sqrt(max(`A`.shape)·eps) is applied, which is robust to the structural rank deficiency of AP (TM) problems (the row and the column totals both sum to the grand total); if *True*, a cutoff equal to `tolerance`.

In the reduced model, the cutoff is applied to each block separately ([Limitations](#limitations)). `rcond` is applied to the singular values of `A`·`Z` since pyclsp 5.0.0 (previously to those of `Z`·`A`ᵀ`A`·`Z`).

`final` : *bool* or *None*, default = *None* (*True*)<br>
If *True*, Step 2 (the convex correction) is solved; if *False*, `x` is the Step 1 estimate.

`alpha` : *float* or *None*, default = *None*<br>
Regularization parameter (weight) of Step 2, a single value in [0, 1]:<br>
- `α = 0`: Lasso (L1 norm), solved with CLARABEL<br>
- `α = 1`: Tikhonov Regularization/Ridge (L2 norm), solved with OSQP (retried with CLARABEL if needed)<br>
- `0 < α < 1`: Elastic Net, solved with CLARABEL; its effect depends on the units of the table (e.g. thousands instead of units; see the limitations of pyclsp)<br>
If *None*, α = 1. All values of α attain the same residual ρ ([Step 2](#step-2)). A *list*, *tuple* or *np.ndarray* of candidates, NaN, inf and values outside [0, 1] raise a *CLSPError* (the selection of α by NRMSE was removed in pyclsp 5.0.0; use `result.model.cv_alpha()`).

`scale` : *bool* or *None*, default = *None* (*False*)<br>
If *True*, the columns of `A` are equilibrated in both steps (useful for totals of very different magnitudes); the minimum-norm selection is then made in the scaled variables.

`*args`, `**kwargs` : optional<br>
CVXPY arguments passed to the CVXPY solver of Step 2 (e.g. `solver="CLARABEL"` or solver tolerances).

### Returns

*TMPinvResult*

`TMPinvResult.full` : *bool*<br>
Indicates if this result comes from the full (non-reduced) model.

`TMPinvResult.model` : *CLSP* or *list* of *CLSP*<br>
A single CLSP object in the full model, or a list of CLSP objects for each reduced block in the reduced model (row-block by row-block; the fits of the last sweep). Each object exposes the CLSP results (see the table below), the condition numbers and the goodness-of-fit statistics, as well as the methods `corr()`, `ttest()` and `cv_alpha()`.

`TMPinvResult.x` : *np.ndarray*<br>
The estimated table of shape *(m, p)* (symmetrized if `symmetric=True`, with `replace_value` in the replaced cells).

`TMPinvResult.replaced` : *np.ndarray*<br>
Boolean mask of shape *(m, p)* of the cells set to `replace_value` (all *False* if none).

`TMPinvResult.sweeps` : *int* or *None*<br>
Number of block sweeps in the reduced model (*None* in the full model).

`TMPinvResult.converged` : *bool* or *None*<br>
Reduced model: *True* if the sweeps met their stopping rule within `sweep_limit`, every block fit of the last sweep converged and no cell was replaced (*None* in the full model). The totals and the known values are not part of it (see `check`).

`TMPinvResult.check` : *dict* or *None*<br>
Reduced model: `"change"`, the stopping criterion of the last sweep (the largest change of a cell in units of its tolerance, times q/(1 − q) of a slow contraction; ≤ 1: settled), and `"residual"`, the largest residual of a total or known value of `x` in units of its tolerance (≤ 1: met; *nan* if a cell was replaced); *None* in the full model ([Reduced Models](#reduced-block-wise-models)).

`TMPinvResult.summarize(i, display)`<br>
An alias of TMPinvResult.summary().

`TMPinvResult.summary(i, display)`<br>
Return or print a summary of the underlying CLSP result:
- `i` : *int*, default = *None*: the index of a reduced-block model in `TMPinvResult.model`, a whole number in 0..len(model)−1 (*True*, strings, lists, *np.nan* and functions raise a *TMPinvInputError*);
- `display` : *bool*, default = *False*: if *True*, prints the summary (*True*, *False*, 0 or 1, else a *TMPinvInputError*, as in pyclsp).

The main attributes of a CLSP fit `model` ([Example 5](#5-reading-the-results-and-diagnostics)):

| Attribute | Meaning |
|---|---|
| `model.x` | CLSP estimate of the (block) table, before the symmetrization and the replacement |
| `model.rho` | smallest residual norm ‖`b` − w*‖₂ of the retained system (after the rank cutoff) attainable under the bounds (*None* if `final=False`; [Step 2](#step-2)) |
| `model.residual` | ‖`b` − `A`z‖₂ of the returned estimate on the original rows |
| `model.status["step1"]` | *'converged'*, *'bvls fallback'* (scipy's BVLS solved the bounded problem) or *'not converged: \<reason\>'* |
| `model.status["final"]` | *'optimal'* or *'optimal_inaccurate'* (verified), *'fallback: \<reason\>'* (z = zhat) or *'skipped'* |
| `model.zhat`, `model.zhat0` | Step 1 estimate (bounded) and the unbounded Step 1 estimate, the anchor of Step 2 |
| `model.fixed`, `model.fixed_at` | components of z in the final working set of Step 1 (fixed at a bound), and the pass at which they were fixed |
| `model.A`, `model.b` | canonical system of the fit |

A fit is usable as intended if `status["step1"]` is *'converged'* or *'bvls fallback'* and `status["final"]` does not start with *'fallback'*.

## Warnings and Troubleshooting

Errors and warnings come from the two packages:

- **Invalid inputs** raise a *TMPinvInputError* (`tmpinv.tmpinv.TMPinvInputError`, with the method `as_dict()` and the attributes `message` and `code`) or, for the arguments passed to CLSP (e.g. `alpha`), a *CLSPError* (`clsp.errors.CLSPError`).
- **A numerical step** that does not reach its target issues a *RuntimeWarning* from pyclsp, and the result is still returned; the outcome is recorded in `model.status` ([Example 5](#5-reading-the-results-and-diagnostics)).

| Message | Cause and remedy |
|---|---|
| *TMPinvInputError*: Both b_row and b_col must be provided. / Minimum length for b_row and b_col is 2. / b_row and b_col must not contain inf or NaN. | Missing, too short or non-finite totals. |
| *TMPinvInputError*: b_row must be a vector (or a matrix of one row or column), got shape …. (likewise `b_col`) | Totals of more than one dimension. A scalar, a vector or an array of shape (k, 1) or (1, k) is accepted. |
| *TMPinvInputError*: i must be a positive whole number. / j must be a positive whole number. | A group size that is not a scalar, finite, positive whole number (e.g. `i=1.9`, `0`, *np.nan*, *True*). |
| *TMPinvInputError*: i and j are too large: the table would have more than … cells. | `len(b_row)`·`i` · `len(b_col)`·`j` cells cannot be indexed (e.g. `i=1e300`); a table below this limit can still exceed the memory (see [Limitations](#limitations)). |
| *TMPinvInputError*: Bounds length … does not match number of variables …. / bounds must be None, a (low, high) pair, or a sequence of (low, high) pairs. / bounds must satisfy low ≤ high. / bounds must be real, not complex. | Malformed `bounds`: the number of pairs must be 1 or `m`·`p`. |
| *TMPinvInputError*: zero_diagonal must be True, False or 'exact'. / zero_diagonal='exact' requires bounds that admit 0 on the diagonal. | A `zero_diagonal` that is not a bool, a number or *'exact'* (e.g. *None*, *np.nan*, a list, another string or an integer too large for a float, such as `10**400`), or `zero_diagonal='exact'` with bounds of a diagonal cell that exclude 0. |
| *TMPinvInputError*: S must have … rows. / S must be a zero-padded subset of ±I. | `S` must have one row per total (`len(b_row)` + `len(b_col)`) and entries in {0, ±1}, at most one nonzero per row and column. An `S` without columns (e.g. `np.empty((4, 0))`) is `S=None`. |
| *TMPinvInputError*: b_row must not contain masked (missing) values. / b_row must be numeric, not a date or time (convert it to numbers explicitly). (likewise `b_col`, `S`, `M`, `b_val`) | An *np.ma* array with masked entries, whose hidden values `np.asarray()` would use, or a *datetime64* / *timedelta64* array, which would become its days or seconds since 1970; also inside a list, a tuple or an object array. |
| *TMPinvInputError*: b_row could not be converted to a numeric array (…). (likewise `b_col`, `S`, `M`, `b_val`) | A conversion method of the input (e.g. `__array__`) raised an exception, which is the cause (`__cause__`) of the error. |
| *TMPinvInputError*: b_row must not contain itself (a cyclic list or array). (likewise `b_col`, `S`, `M`, `b_val`) | A list or object array that contains itself, also at a deeper level. A list repeated without a cycle (`[r, r]`) is accepted. |
| *CLSPError*: solver must be None or the name of a CVXPY solver (a string). / tolerance must be a finite positive number. | A `solver` that is not one string (e.g. a list or an array of names), or an invalid `tolerance`, also in the reduced model; `tolerance=None` is the default. |
| *TMPinvInputError*: Both M and b_val must be defined. / M must be a matrix (or a vector for one row), got … dimensions. / M must have exactly … columns. / b_val must not contain inf or NaN. / M and b_val must have the same number of rows: … vs …. | Inconsistent known values (e.g. a scalar or a 3-D `M`). |
| *TMPinvInputError*: reduced must be a pair of whole numbers (rows, columns), each ≥ 3. / Each reduced block must be at least (3, 3) …. / Grouped totals (i, j > 1) are not supported in the reduced model. / r > 1 (the residual-sign refinement) is not supported in the reduced model with more than one block; …. / M must consist of rows of the identity matrix in the reduced model. / sweep_limit must be a positive whole number. | Unsupported reduced-model inputs. `sweep_limit` is checked in the reduced model only (it is ignored in the full model). |
| *TMPinvInputError*: symmetric=True requires a square matrix (m == p). | `symmetric=True` for a non-square table. |
| *TMPinvInputError*: Reduced model: please supply the block index using i=#. / i must be in 0..*n*−1 for reduced model. / display must be True or False. | `summary()` of a reduced model without or with an invalid block index (not a whole number in range, e.g. *True*, *"0"*, *np.nan* or a function), or a `display` that is not *True*, *False*, 0 or 1. |
| *CLSPError*: alpha must be a single value in [0, 1] …. | A list, tuple or array of α, or an invalid α. |
| *UserWarning*: User-provided S is ignored in the reduced model. | `S` together with `reduced`. |
| *RuntimeWarning*: Reduced model: the block sweeps did not converge in … sweeps (largest change of a cell … times its tolerance…); increase sweep_limit. | The last table is returned (`converged` *False*); it may not reproduce the totals. Increase `sweep_limit` or use larger blocks. |
| *RuntimeWarning*: Reduced model: after … sweeps, a total or known value of the table is unmet by … times its tolerance, although the row and column totals agree (…); compare with the full model. | Known values or bounds that conflict with the totals, or sweeps that stopped far from the fit (`check`). Compare with the full model (`reduced=None`), whose least-squares fit shows whether the data conflict. |
| *RuntimeWarning*: Bounded least-squares active set did not converge (…); using scipy BVLS | The result is a verified bounded least-squares solution (`status["step1"]` = *'bvls fallback'*); usually nothing to do. |
| *RuntimeWarning*: Bounded least-squares active set did not converge (…); the last feasible estimate is kept | Not a verified least-squares solution: the cells of this (block) model are set to `replace_value`. Try `scale=True`, a larger `iteration_limit` or a larger `rcond`. |
| *RuntimeWarning*: Step 2 failed (…); falling back to zhat | The Step 1 estimate (a bounded least-squares solution) is returned; try `scale=True` or another solver (`solver="CLARABEL"`). |

## Limitations

- **Soft totals and known values.** The totals, the known values and the rows of `zero_diagonal=True` are least-squares rows: in an inconsistent system, they are traded off against each other. Individual rows may still be met exactly (Examples [2](#2-a-zero-diagonal-soft-rows-vs-exact-zeros), [3](#3-inconsistent-totals-ρ-residual-and-status) and [5](#5-reading-the-results-and-diagnostics)). Exact restrictions are available only as `bounds` (non-negativity, upper limits, fixed cells, `zero_diagonal="exact"`); `S` with signed slacks makes a total an inequality only on its feasible side.
- **Reduced model: convergence.** With `r` = 1, and if every block keeps the nonzero singular directions needed for its least-squares update (as with the default cutoff), the sweeps converge toward a least-squares fit of the full problem. This fit is not necessarily the minimum-norm (Step 2) solution of the full model, so that the estimate differs from the full-model estimate when the least-squares solution is not unique ([Example 4](#4-reduced-block-wise-models)). The convergence is linear and can be slow (several dozen sweeps of one CLSP fit per block): the stopping rule allows for a slow contraction, the extrapolation shortens it, a sweep limit reached issues a *RuntimeWarning*, and a total or known value left unmet although the totals agree issues another (`check`).
- **Reduced model: restrictions.** `M` must select cells; `r` > 1 (with more than one block), `S` and grouped totals are not supported; `result.model` holds the block fits of the last sweep only.
- **Blockwise rank cutoffs.** A cutoff `rcond` is applied to the singular values of each block, not of the full design, so that the sweeps then fit another objective than the full model with the same cutoff, and the result depends on the partition. A 4 × 4 table with unit totals, a known unit diagonal and x ≥ 0 shows this:
  - with `rcond=0.4`, `reduced=(3,3)` gave 0.6213 on the diagonal (and a larger residual on the truncated full design than the full model), `reduced=(3,5)` recovered the identity and `reduced=(4,4)` gave 0.4130 on three diagonal cells;
  - with the default cutoff, the identity is recovered.
- **Units.** The tolerances of the sweeps scale with the cells, the totals and the known values, so that the units of the table hardly change the number of sweeps. For 0 < α < 1, the Elastic Net estimate of Step 2 depends on the units (in the full model as well), since its L1 and L2 terms scale differently.
- **Symmetrization after the fit.** `symmetric=True` averages the estimate with its transpose after the fit: asymmetric bounds can then be violated (the cells are set to `replace_value`, [Example 6](#6-replace_value-and-replaced)), and known cells are preserved only if their mirror cells are known with the same values.
- **Step 2 needs active bounds.** Without bounds (and signed slacks), Step 2 returns the Step 1 estimate for every α.
- **Heuristic diagnostics.** The t-tests, the sensitivity bands and the correlogram of pyclsp are heuristic diagnostics without statistical coverage (see the pyclsp documentation).
- **Dense matrices.** All matrices are dense NumPy arrays, and the number of unknowns is m·p: the canonical matrix of a full model has (m + p + k) × m·p entries, and pyclsp computes its SVD and stores a (m·p) × (m·p) projector `Z`. Larger tables require the reduced model or another method.
  - The pyclsp documentation reports about 0.3 s and 20 MB for a 40 × 40 table and 4 s and 328 MB for an 80 × 80 table (`bounds=(0, None)`).
  - In an external stress test (peak process memory, one run each), the full model used about 0.9 GB for a 64 × 64 table and exceeded 1 GB at 128 × 128, while the reduced model completed 128 × 128 in about 140 MB.

## Citing

If you use TMPinv in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`tmpinv.__version__`):

pytmpinv, version 5.1.0: Tabular Matrix Problems via Pseudoinverse Estimation [Python package]. [https://github.com/econcz/pytmpinv](https://github.com/econcz/pytmpinv)

```bibtex
@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@software{pytmpinv,
  title   = {pytmpinv: Tabular Matrix Problems via Pseudoinverse Estimation},
  version = {5.1.0},
  url     = {https://github.com/econcz/pytmpinv}
}
```

## Acknowledgements

The preparation of versions 5.0.0, 5.0.1 and 5.1.0 — code changes, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

## License

MIT License — see the [LICENSE](https://github.com/econcz/pytmpinv/blob/main/LICENSE) file.
