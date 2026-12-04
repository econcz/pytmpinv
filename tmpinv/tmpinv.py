import warnings
import datetime
import numbers
import numpy as np
from typing import Sequence
from collections.abc import Sequence as sq
from clsp import CLSP

class TMPinvInputError(Exception):
    """
    Exception raised for malformed or missing input of tmpinv() or of
    TMPinvResult.summary().

    The message and an optional error code are stored as attributes;
    str() appends the code, and as_dict() returns both for structured
    logging.

    Parameters
    ----------
    message : str, optional
        Description of the error. Defaults to a generic TMPinv message.

    code : int or str, optional
        Optional error code or identifier for downstream handling.

    Attributes
    ----------
    message : str
        Human-readable error message.

    code : int or str
        Optional error code for custom handling or debugging.

    Usage
    -----
    raise TMPinvInputError("Both b_row and b_col must be provided", code=201)
    """
    def __init__(
        self,
        message: str = "An error occurred in TMPinv",
        code: int | str | None = None,
    ):
        self.message = message
        self.code    = code
        full_message = (f"{message} (Code: {code})" if code is not None
                        else message)
        super().__init__(full_message)

    def __str__(self) -> str:
        return (self.message if self.code is None
                else f"{self.message} [Code: {self.code}]")

    def as_dict(self) -> dict:
        """
        Return the error as a dictionary for structured logging or JSON output.
        """
        return {"error": self.message, "code": self.code}

class TMPinvResult:
    """
    Result container of tmpinv().

    Attributes
    ----------
    full : bool
        Indicates if this result comes from the full (non-reduced) model.

    model : CLSP or list of CLSP
        A single CLSP object in the full model, or a list of CLSP objects,
        one per block (row-block by row-block), in the reduced model: the
        block fits of the last sweep.

    x : np.ndarray
        The estimated table of shape (m, p), symmetrized if
        symmetric=True, with `replace_value` in the replaced cells.

    replaced : np.ndarray
        Boolean mask of shape (m, p) of the cells of `x` set to
        `replace_value` in `tmpinv()` (all False if none).

    sweeps : int or None
        Number of block sweeps in the reduced model (None in the full
        model).

    converged : bool or None
        Reduced model: True if the sweeps settled (their stopping rule was
        met within `sweep_limit` sweeps), every block fit of the last
        sweep converged and no cell was replaced (`replaced`); None in the
        full model. The totals and known values are not part of it (see
        `check`): an inconsistent table also converges.

    check : dict or None
        Reduced model: "change", the stopping criterion of the last sweep
        (the largest change of a cell in units of its tolerance, times
        q/(1 - q) of a slow contraction; ≤ 1: settled), and "residual",
        the largest residual of a total or known value of `x` in units of
        its tolerance (≤ 1: met; nan if a cell was replaced); None in the
        full model.
    """
    def __init__(
        self,
        full: bool,
        model,
        x: np.ndarray,
        replaced: np.ndarray | None = None,
    ):
        self.full      = full
        self.model     = model
        self.x         = x
        self.replaced  = (np.zeros(np.shape(x), dtype=bool) if replaced is None
                          else replaced)
        self.sweeps    = None
        self.converged = None
        self.check     = None

    def summarize(self, i: int | None = None, display: bool = False):
        """
        An alias of summary().
        """
        return self.summary(i=i, display=display)

    def summary(self, i: int | None = None, display: bool = False):
        """
        Return or print the summary of the CLSP fit (of block `i` in the
        reduced model).

        Parameters
        ----------
        i : int or None, default = None
            Index of a reduced-block model in `model` (reduced model only),
            a whole number in 0..len(model)-1 (else a TMPinvInputError).
        display : bool, default = False
            If True, prints the summary instead of returning a dictionary
            (True, False, 0 or 1, else a TMPinvInputError).
        """
        display = _flag(display, "display")            # as in pyclsp
        if not isinstance(self.model, list):
            return self.model.summarize(display=display)
        if i is None:
            raise TMPinvInputError("Reduced model: please supply the block " +
                                   "index using i=#.")
        return (self.model[_block(i, len(self.model))]
                .summarize(display=display))

def TMPinvSolve(
    S: Sequence[Sequence[float]] | None = None,
    M: Sequence[Sequence[float]] | None = None,
    b_row: Sequence[float] | None = None,
    b_col: Sequence[float] | None = None,
    b_val: Sequence[float] | None = None,
    i: int = 1,
    j: int = 1,
    zero_diagonal: bool = False,
    reduced: tuple[int, int] | None = None,
    symmetric: bool = False,
    bounds: list[tuple[float | None, float | None]] | None = None,
    slack_sign: bool | None = None,
    cond_tolerance: float | None = None,
    sweep_limit: int = 100,
    *args,
    **kwargs,
) -> TMPinvResult:
    """
    Solve a tabular matrix estimation problem via Convex Least Squares
    Programming (CLSP), as a full model or by block sweeps (reduced).

    This is the solver called by tmpinv(), which normalizes `bounds`,
    sets the bounds of zero_diagonal='exact' and applies `replace_value`.

    Parameters
    ----------
    S : array_like of shape (m + p, m + p), optional
        A diagonal sign slack (surplus) matrix with entries in {0, ±1}:
        -  0 encodes an equality row (== b_row or b_col),
        -  1 encodes a less-than-or-equal (≤) row,
        - –1 encodes a greater-than-or-equal (≥) row.
        The first `m` diagonal entries correspond to the row totals and
        the remaining `p` to the column totals; with grouped totals, `m`
        and `p` are the lengths of `b_row` and `b_col`. The conditions
        require signed slacks (`slack_sign`); the rows remain
        least-squares rows on their infeasible side. Zero columns may be
        omitted; an S without columns, e.g. of shape (m + p, 0), is
        S = None.
    M : array_like of shape (k, m * p), optional
        A model matrix, e.g. with entries in {0, 1}. Each row is a linear
        model row on the table stored row by row, with its right-hand
        side in `b_val`; typically the selection of known cells
        (least-squares rows, like the totals).
    b_row : array_like of shape (m,)
        Right-hand side vector of row totals: a vector, also an array of
        shape (m, 1) or (1, m). Arrays of more dimensions raise a
        TMPinvInputError. In b_row, b_col, S, M and b_val, masked entries
        (np.ma) and dates or times (datetime64, timedelta64, datetime),
        also inside lists, tuples and object arrays, and a failing
        conversion method (e.g. __array__) raise a TMPinvInputError.
    b_col : array_like of shape (p,)
        Right-hand side vector of column totals (as `b_row`).
    b_val : array_like of shape (k,)
        Right-hand side vector of the model rows `M`, e.g. the known cell
        values.
    i : int, default = 1
        Number of rows in a row group: each entry of `b_row` is the sum
        of `i` consecutive rows, and the table has len(b_row) * i rows.
    j : int, default = 1
        Number of columns in a column group: each entry of `b_col` is the
        sum of `j` consecutive columns, and the table has len(b_col) * j
        columns.
    zero_diagonal : bool, default = False
        If True, adds the soft model rows x_kk = 0 (least-squares rows;
        see `tmpinv()` for an exact zero diagonal).
    reduced : tuple of (int, int), optional
        Dimensions of the reduced problem. If specified, the problem is
        estimated by block-coordinate sweeps over contiguous submatrices
        of the original table. For example, reduced = (6, 6) implies 5×5
        data blocks (edge blocks may be smaller).
    symmetric : bool, default = False
        If True, enforces symmetry of the estimated solution matrix as
        x = 0.5 * (x + x.T). Applies to TMPinvResult.x only (after the
        sweeps in the reduced model). For TMPinvResult.model symmetry,
        add explicit symmetry constraints to M in a full-model solve
        instead of using this flag.
    bounds : list of (low, high) or None, default = None
        Bounds on the m * p cells, one pair per cell (None = unbounded
        side), as normalized by `tmpinv()`. Enforced exactly by CLSP.
    slack_sign : bool or None, default = None
        If True, the slack variables of `S` must be ≥ 0. If None, True if
        `S` is supplied, False otherwise. Ignored in the reduced model.
    cond_tolerance : float or None, default = None
        Singular-value cutoff for the custom condition number function.
        If None, the implementation uses an internal relative cutoff of
        1e-14.
    sweep_limit : int, default = 100
        Maximum number of block sweeps in the reduced model, a positive
        whole number (else a TMPinvInputError); ignored in the full model.
        The sweeps stop when the change of every cell is at most
        `tolerance` (of CLSP) times its scale, the larger of |x_ij| and
        the terms of its smallest row, column or known value (e.g. |b_i|
        + Σ_j |x_ij|), plus a rounding floor 30·eps·max(‖b‖₂, max |x|),
        and, while the sweeps contract steadily by a factor q ≥ 0.5, when
        the change times q/(1 - q) is; otherwise, a RuntimeWarning that
        reports both is issued (TMPinvResult.converged, .check).

    Returns
    -------
    TMPinvResult
        An object containing the fitted CLSP model(s) and the solution
        matrix `x`.

    Notes
    -----
    - Reduced model: the full problem is solved by block-coordinate
      (Gauss–Seidel) sweeps. Each block is fitted by CLSP with the other
      blocks fixed: its totals are the totals minus the sums of the other
      blocks, and its known values and bounds are those of its cells.
      The sweeps start from the minimum-norm table of the totals, with
      the known values inserted (the mean of repeated cells) and clipped
      to the bounds. While three sweeps contract steadily by a factor q
      (0.5 ≤ q < 1), the table is extrapolated along the last sweep by
      q/(1 - q) (clipped to the bounds); the extrapolation is undone if
      the next sweep changes the table more than the last one did, and
      the sweep from it does not stop the sweeps.
    - Check: when the sweeps stop, every total and known value of the
      full table is compared with its tolerance, sqrt(`tolerance`) times
      its terms (as the row check of CLSP) plus 4 times the tolerances
      of the stopping rule of its cells. If one is unmet while the row
      and column totals agree (their sums differ by at most the smallest
      tolerance of a total), a RuntimeWarning is issued: known values or
      bounds that conflict with the totals, or sweeps that stopped far
      from the fit. Totals that disagree cannot be met by any table;
      their least-squares fit is not warned about (TMPinvResult.check).
      `converged` and `check` describe the returned table, after the
      symmetrization (which can miss a known value whose mirror cell
      differs, as in the full model; the warning concerns the table of
      the sweeps) and after `replace_value` in `tmpinv()`.
    - Convergence: with r = 1, and if every block keeps the nonzero
      singular directions needed for its least-squares update (rcond is
      applied to each block separately; the default cutoff removes only
      numerically negligible singular values), the sweeps converge toward
      a least-squares fit of the full problem, not necessarily the
      minimum-norm one.
    - In the reduced model, `S` is ignored, and `M` must consist of rows
      of an identity matrix (known cells); other model matrices cannot be
      mapped to the blocks. Repeated cells, e.g. a known diagonal cell
      with zero_diagonal=True, are kept as separate rows of their block.
      Grouped totals (i, j > 1) are not supported.
    - With more than one block, only r = 1 is supported (a
      TMPinvInputError otherwise); one block equals the full model.
    - `bounds` are sliced block-wise in the reduced model.
    """
    # (m), (p) Check the parameters and get the dimensions of the table
    if b_row is None or b_col is None:
        raise TMPinvInputError("Both b_row and b_col must be provided.")
    b_row = _totals(b_row, "b_row").reshape(-1, 1)     # a scalar: length 1
    b_col = _totals(b_col, "b_col").reshape(-1, 1)
    if len(b_row) < 2 or len(b_col) < 2:
        raise TMPinvInputError("Minimum length for b_row and b_col is 2.")
    if not np.isfinite(b_row).all() or not np.isfinite(b_col).all():
        raise TMPinvInputError("b_row and b_col must not contain inf or NaN.")
    i, j = _whole(i, "i"), _whole(j, "j")
    m    = b_row.shape[0] * i
    p    = b_col.shape[0] * j
    _cells(m, p)                                       # i, j not too large
    if S is not None:
        n_rows = b_row.shape[0] + b_col.shape[0]
        S      = _numeric(S, "S")
        if S.ndim != 2:                                # a scalar or vector
            raise TMPinvInputError("S must be a 2-D array.")
        if S.shape[0] != n_rows:
            raise TMPinvInputError(f"S must have {n_rows} rows.")
        if (not np.all((S == -1) | (S == 0) | (S == 1)) or
                np.abs(S).sum(axis=0).max(initial=0) > 1 or
                np.abs(S).sum(axis=1).max(initial=0) > 1):
            raise TMPinvInputError("S must be a zero-padded subset of ±I.")
        # no slack columns: the same as S = None
        if S.shape[1] == 0:
            S = None
    if M is not None:
        if b_val is None:
            raise TMPinvInputError("Both M and b_val must be defined.")
        M = _numeric(M, "M")
        if M.ndim == 1:
            M = M.reshape(1, -1)
        if M.ndim != 2:                                # e.g. a scalar
            raise TMPinvInputError(f"M must be a matrix (or a vector for one "
                                   f"row), got {M.ndim} dimensions.")
        if M.shape[1] != m * p:
            raise TMPinvInputError(f"M must have exactly {m * p} columns.")
    if b_val is not None:
        if M is None:
            raise TMPinvInputError("Both M and b_val must be defined.")
        b_val = _numeric(b_val, "b_val").reshape(-1, 1)
        if not np.isfinite(b_val).all():
            raise TMPinvInputError("b_val must not contain inf or NaN.")
    if M is not None and b_val is not None:
        if M.shape[0] != b_val.shape[0]:
            raise TMPinvInputError(f"M and b_val must have the same number "
                                   f"of rows: "
                                   f"{M.shape[0]} vs {b_val.shape[0]}.")
    if bounds is not None and len(bounds) != m * p:
        raise TMPinvInputError(f"bounds must have exactly {m * p} pairs.")
    kw = {k: v for k, v in kwargs.items() if k not in {"b",
                                                       "S", "M",
                                                       "m", "p",
                                                       "i", "j",
                                                       "zero_diagonal",
                                                       "symmetric", "bounds",
                                                       "slack_sign"}}

    # (result) Full model: one CLSP fit of the whole table
    if reduced is None:
        result   = TMPinvResult(True, None, np.empty((m, p), dtype=float))
        b_blocks = [b_row, b_col]
        if b_val is not None:
            b_blocks.append(b_val)
        b = np.vstack(b_blocks)
        result.model = CLSP().solve(*args,
                                    problem='ap', b=b,
                                    S=S,
                                    M=M,
                                    m=m,
                                    p=p,
                                    i=i,
                                    j=j,
                                    zero_diagonal=zero_diagonal,
                                    bounds=bounds,
                                    slack_sign=(S is not None
                                                if slack_sign is None
                                                else slack_sign),
                                    cond_tolerance=cond_tolerance,
                                    **kw)
        result.x = result.model.x
        result.replaced[:, :] = result.model.status["step1"].startswith(
                                    "not converged")

    # (result) Reduced model: block-coordinate sweeps
    else:
        try:
            if len(reduced) != 2:
                raise ValueError
            reduced = tuple(_whole(v, "reduced") for v in reduced)
        except (TypeError, ValueError, TMPinvInputError):
            raise TMPinvInputError("reduced must be a pair of whole numbers "
                                   "(rows, columns), each ≥ 3.")
        if reduced[0] < 3 or reduced[1] < 3:
            raise TMPinvInputError("Each reduced block must be at least "
                                   "(3, 3), i.e. 2×2 data blocks.")
        # a whole number (int() would turn 1.9 into 1)
        sweep_limit = _whole(sweep_limit, "sweep_limit")
        if i != 1 or j != 1:
            raise TMPinvInputError("Grouped totals (i, j > 1) are not "
                                   "supported in the reduced model.")
        # r > 1 (the residual-sign refinement) builds the slacks of a block
        # from its own residuals, which change between the block updates,
        # so that the sweeps would not minimize a common objective: a 4×4
        # table with unit totals, a known unit diagonal and x ≥ 0, whose
        # only solution is the identity, gave 0.625 on the diagonal with
        # reduced=(3, 3), r=2 and every block 'optimal'. One block is the
        # full model; an invalid r is left to CLSP (CLSPError).
        r_ = kwargs.get("r", 1)
        if (isinstance(r_, numbers.Real) and
               not isinstance(r_, (bool, np.bool_)) and _float(r_) and
               r_ > 1 and (m > reduced[0] - 1 or p > reduced[1] - 1)):
            raise TMPinvInputError("r > 1 (the residual-sign refinement) is "
                                   "not supported in the reduced model with "
                                   "more than one block; use r=1 or the "
                                   "full model.")
        result   = TMPinvResult(False, [], np.empty((m, p), dtype=float))
        m_subset = reduced[0] - 1
        p_subset = reduced[1] - 1
        # the stopping tolerance; an invalid value is left to CLSP
        tol      = kwargs.get("tolerance")
        tol      = (float(tol) if (isinstance(tol, numbers.Real) and
                                   not isinstance(tol, (bool, np.bool_)) and
                                   _float(tol))
                    else np.sqrt(np.finfo(float).eps))

        if zero_diagonal:                              # as known zeros in M
            M_diag = np.zeros((min(m, p), m * p))
            b_diag = np.zeros((min(m, p),     1))
            for k in range(min(m, p)):
                M_diag[k, k * p + k] = 1
            M     = (M_diag.copy() if M is None or M.size == 0
                                   else np.vstack([M, M_diag]))
            b_val = (b_diag.copy() if b_val is None or b_val.size == 0
                                   else np.vstack([b_val, b_diag]))
            del M_diag, b_diag
        # (cells), (vals) The cell and value of every model row, repeated
        # cells kept as separate rows; (X_true) their mean, for the start
        cells = np.empty(0, dtype=int)
        vals  = np.empty(0, dtype=np.float64)
        if M is not None:
            if not ((np.isclose(M, 0) | np.isclose(M, 1)).all() and
                    (np.isclose(M, 1).sum(axis=1) == 1).all()):
                raise TMPinvInputError("M must consist of rows of the "
                                       "identity matrix in the reduced model.")
            cells = np.argmax(M, axis=1)               # M has m * p columns
            vals  = b_val.ravel(order='C')
        n_obs  = np.bincount(cells, minlength=m * p).reshape(m, p)
        X_true = np.where(n_obs > 0,
                          np.bincount(cells, vals, m * p).reshape(m, p) /
                          np.maximum(n_obs, 1),
                          np.nan)
        r_obs, c_obs = np.divmod(cells, p)
        # (f_b) Size of the totals and known values, for the rounding floor
        # of the stopping rule and of the check
        f_b          = _norm(np.concatenate([b_row.ravel(), b_col.ravel(),
                                             vals]))

        if S is not None and np.size(S) > 0:
            warnings.warn("User-provided S is ignored in the reduced model.",
                          UserWarning)

        # (x_lb), (x_ub) Bounds on the cells
        x_lb = np.full((m, p), -np.inf)
        x_ub = np.full((m, p),  np.inf)
        if bounds is not None:
            x_lb = np.array([-np.inf if l is None else l
                             for l, _ in bounds]).reshape(m, p)
            x_ub = np.array([np.inf if h is None else h
                             for _, h in bounds]).reshape(m, p)

        # (x) Start: the min-norm fit of the totals (shifted to a common
        # grand total), with the known values inserted, clipped to bounds
        shift  = (b_col.sum() - b_row.sum()) / (m + p)
        x      = ((b_row + shift) / p + (b_col.T - shift) / m -
                  (b_row.sum() + m * shift) / (m * p))
        x      = np.clip(np.where(np.isnan(X_true), x, X_true), x_lb, x_ub)
        blocks = [(m_start, min(m_start + m_subset, m),
                   p_start, min(p_start + p_subset, p))
                  for m_start in range(0, m, m_subset)
                  for p_start in range(0, p, p_subset)]

        # (x) Block-coordinate (Gauss–Seidel) sweeps on the full problem
        steps = []                                     # changes since a jump
        keep  = None                                   # (x, change) before
        q_s   = (np.nan, 0)                            # last steady q, sweep
        wait  = 0                                      # no jump before it
        done  = False                                  # the rule was met
        for n_sweep in range(1, 1 + int(sweep_limit)):
            x_prev       = x.copy()
            result.model = []
            for m_start, m_end, p_start, p_end in blocks:
                x_rest = x.copy()                      # the other blocks
                x_rest[m_start:m_end, p_start:p_end] = 0.0
                B_subset = None
                b_subset = [(b_row - x_rest.sum(axis=1, keepdims=True)
                            )[m_start:m_end],
                            (b_col - x_rest.sum(axis=0).reshape(-1, 1)
                            )[p_start:p_end]]
                M_subset = None
                if bounds is not None:
                    B_subset = [bounds[r * p + c]
                                for r in range(m_start, m_end)
                                for c in range(p_start, p_end)]
                if M is not None:
                    in_block = ((r_obs >= m_start) & (r_obs < m_end) &
                                (c_obs >= p_start) & (c_obs < p_end))
                    if in_block.any():                 # rows of M, not means
                        local = ((r_obs - m_start) * (p_end - p_start) +
                                 (c_obs - p_start))[in_block]
                        b_subset.append(vals[in_block].reshape(-1, 1))
                        M_subset = np.eye((m_end - m_start) *
                                          (p_end - p_start))[local, :]
                tmp = CLSP().solve(*args,
                                   problem='ap', b=np.vstack(b_subset),
                                   M=M_subset,
                                   m=m_end - m_start,
                                   p=p_end - p_start,
                                   i=i,
                                   j=j,
                                   zero_diagonal=False,
                                   bounds=B_subset,
                                   cond_tolerance=cond_tolerance,
                                   **kw)
                result.model.append(tmp)
                x[m_start:m_end, p_start:p_end] = tmp.x
                result.replaced[m_start:m_end, p_start:p_end] = (
                    tmp.status["step1"].startswith("not converged"))
            # every cell within tol of its own scale (normwise, tol·max |x|
            # stopped a 4 × 4 table with a cell of 1e8 and a known unit
            # diagonal after 22 sweeps at 0.40 on the diagonal, while the
            # unit cells still moved by 0.3 per sweep), in units of its
            # tolerance (≤ 1: settled); an all-zero table stops at once
            t_x    = tol * _scale(x, b_row, b_col, cells, vals)
            fl_x   = _floor(x, f_b)
            change = _ratio(np.abs(x - x_prev), t_x, fl_x)
            # a pending extrapolation (below) is kept if the sweep from it
            # changed the table less than the sweep before it; otherwise
            # the table before it is restored (early sweeps are not yet in
            # their asymptotic contraction) and no extrapolation follows
            # for 10 sweeps; a kept one does not end the sweeps (a sweep
            # from it can barely move a cell that the next sweep moves 60
            # times as much: a zero row stopped at 35 times its tolerance)
            jumped = keep is not None
            if keep:
                if change > keep[1]:
                    x, change, steps = keep[0], keep[1], []
                    keep, wait       = None, n_sweep + 10
                    continue
                keep, steps = None, []
            # (q) A steady contraction of the last three sweeps: with q
            # close to 1, a change within tolerance can leave an error of
            # change·q/(1 - q) (on a table of 1e9 next to small cells,
            # q = 0.97 stopped 20 times the tolerance away from the fit),
            # so that the rule asks for that estimate; the last steady q
            # counts for 10 sweeps (the ratios of a slow contraction
            # fluctuate, and an extrapolation restarts the steps)
            steps = (steps + [x - x_prev])[-3:]
            q     = _contraction(steps, t_x + fl_x)
            q_s   = (q, n_sweep) if q == q else q_s
            q_e   = q_s[0] if n_sweep - q_s[1] < 10 else np.nan
            f_q   = max(1.0, q_e / (1.0 - q_e)) if q_e == q_e else 1.0
            if change * f_q <= 1.0 and not jumped:
                done = True
                break
            # (x) Extrapolation of the steady contraction: the error decays
            # as q^k along the last step, and x + q/(1 - q)·(x - x_prev),
            # clipped to the bounds, skips its tail; the next sweep starts
            # from it, and the one after it decides convergence
            if q == q and n_sweep >= wait and n_sweep + 1 < sweep_limit:
                keep = (x.copy(), change)
                x    = np.clip(x + q / (1.0 - q) * steps[-1], x_lb, x_ub)
        else:
            # with the factor of a slow contraction (a change of 0.27 times
            # its tolerance alone read as settled)
            slow = (f"; times q/(1 - q) = {f_q:.3g} of a slow contraction, "
                    f"{change * f_q:.3e}" if f_q > 1.0 else "")
            warnings.warn(f"Reduced model: the block sweeps did not converge "
                          f"in {n_sweep} sweeps (largest change of a cell "
                          f"{change:.3e} times its tolerance{slow}); "
                          f"increase sweep_limit.", RuntimeWarning)
        # (check) Every total and known value of the full table; a settled
        # sweep can still be far from the fit if the sweeps contract slowly
        # or if known values or bounds conflict with the totals. Totals
        # that disagree cannot be met by any table (their least-squares
        # fit misses them, as in the full model), so that they are only
        # reported in result.check
        resid, agree = _check(x, b_row, b_col, cells, vals, tol, f_b)
        if done and agree and resid > 1.0:
            warnings.warn(f"Reduced model: after {n_sweep} sweeps, a total "
                          f"or known value of the table is unmet by "
                          f"{resid:.3e} times its tolerance, although the "
                          f"row and column totals agree (known values or "
                          f"bounds that conflict with the totals, or "
                          f"sweeps that stopped far from the fit); compare "
                          f"with the full model.", RuntimeWarning)
        result.x         = x
        result.sweeps    = n_sweep
        # the sweeps settled and every block fit of the last sweep
        # converged (tmpinv() also sets False if it replaces a cell)
        result.converged = bool(done and not result.replaced.any())
        result.check     = {"change": float(change * f_q), "residual": resid}

    # (x) Symmetrize after the fit (result.x only, not result.model)
    if symmetric:
        if result.x.shape[0] != result.x.shape[1]:
            raise TMPinvInputError("symmetric=True requires a square matrix "
                                   "(m == p).")
        result.x = float(0.5) * (result.x + result.x.T)
        # the residual of the returned table (the warning above concerns
        # the sweeps: the symmetrization can miss a known value whose
        # mirror cell differs, as in the full model)
        if not result.full:
            result.check["residual"] = _check(result.x, b_row, b_col, cells,
                                              vals, tol, f_b)[0]

    return result

def tmpinv(
    bounds: (list[tuple[float | None, float | None]]
             | tuple[float | None, float | None] | None) = None,
    replace_value: float | None = np.nan,
    tolerance: float = np.sqrt(np.finfo(float).eps),
    iteration_limit: int = 50,
    cond_tolerance: float | None = None,
    *args,
    **kwargs,
) -> TMPinvResult:
    """
    Solve a tabular matrix estimation problem via Convex Least Squares
    Programming (CLSP) with exactly enforced cell-value bounds.

    Parameters
    ----------
    bounds : sequence of (low, high), optional
        Bounds on the cell values, e.g. (0, None). A single pair (low,
        high), also a list or tuple of one pair, is applied to all m * p
        cells; a sequence of m * p pairs (row-major) or an array of shape
        (m * p, 2) gives one pair per cell. None, np.nan and ±np.inf
        denote an unbounded side; low = high fixes a cell. The bounds are
        enforced exactly by CLSP (block-wise in the reduced model).
    replace_value : float or None, default = np.nan
        Replacement value for the cells of a full or block model whose
        bounded first step did not converge (status "step1" starting with
        'not converged') and for the cells that violate their bounds by
        more than `tolerance`, e.g. after the symmetrization with
        asymmetric bounds; with symmetric=True, the mirror cells of
        replaced cells are replaced as well. If None, no cell is replaced.
        The replaced cells are marked in TMPinvResult.replaced.
    tolerance : float, optional
        Tolerance of CLSP, of the bound check of `replace_value` and of
        the sweeps of the reduced model. Default (also for None) is the
        square root of machine epsilon.
    iteration_limit : int, default = 50
        Maximum number of iterations of the refinement loop (r > 1) and of
        the passes of the bounded first step in CLSP.
    cond_tolerance : float or None, default = None
        Singular-value cutoff for the custom condition number function.
        If None, the implementation uses an internal relative cutoff of
        1e-14.
    *args, **kwargs : additional arguments
        Passed directly to TMPinvSolve() (e.g. b_row, b_col, S, M, b_val,
        i, j, reduced, sweep_limit, symmetric) and CLSP (e.g. r, Z, rcond,
        final, alpha, scale, slack_sign and CVXPY solver arguments). In
        addition, zero_diagonal='exact' sets the bounds of the diagonal
        cells to (0, 0) instead of adding the soft model rows of
        zero_diagonal=True.

    Returns
    -------
    TMPinvResult
        An object containing the fitted CLSP model(s), the solution
        matrix `x` and the mask `replaced`; in the reduced model also
        `sweeps`, `converged` and `check`.

    Notes
    -----
    - Reduced model: the sweeps stop when the change of every cell is
      within `tolerance` of its own scale plus a rounding floor (and
      within it times q/(1 - q) while they contract slowly by a factor
      q), not of the largest cell; a RuntimeWarning is issued at
      `sweep_limit` (default 100). `converged` is True if the sweeps
      settled, every block fit of the last sweep converged and no cell
      was replaced.
    - The totals and known values are then checked (`check`). A
      RuntimeWarning is issued if one is unmet while the row and column
      totals agree (known values or bounds that conflict with the
      totals, or sweeps that stopped far from the fit); totals that
      disagree are fitted by least squares, as in the full model, without
      a warning. See TMPinvSolve() for the details.

    Examples
    --------
    >>> import numpy as np
    >>> from tmpinv import tmpinv
    >>> # AP (TM) 3 x 3 with known row and column sums and x >= 0
    >>> result = tmpinv(b_row=[1, 10, 10], b_col=[1, 10, 10], bounds=(0, None))
    >>> print(np.round(result.x, 4))
    [[0.   0.5  0.5 ]
     [0.5  4.75 4.75]
     [0.5  4.75 4.75]]
    """
    # (n_cells) Check the totals and get the number of cells
    if kwargs.get("b_row") is None or kwargs.get("b_col") is None:
        raise TMPinvInputError("Both b_row and b_col must be provided.")
    for name in ("b_row", "b_col"):                    # a scalar: length 1
        kwargs[name] = _totals(kwargs[name], name)
    if "symmetric" in kwargs:                          # strict flag
        kwargs["symmetric"] = _flag(kwargs["symmetric"], "symmetric")
    if len(kwargs.get("b_row")) < 2 or len(kwargs.get("b_col")) < 2:
        raise TMPinvInputError("Minimum length for b_row and b_col is 2.")
    m       = len(kwargs.get("b_row")) * _whole(kwargs.get("i", 1), "i")
    p       = len(kwargs.get("b_col")) * _whole(kwargs.get("j", 1), "j")
    n_cells = _cells(m, p)
    # None gives the default, also for the bound check below
    if tolerance is None:
        tolerance = np.sqrt(np.finfo(float).eps)
    if replace_value is not None and (isinstance(replace_value,
                                                 (bool, np.bool_)) or
                                      not isinstance(replace_value,
                                                     numbers.Real) or
                                      not _float(replace_value)):
        raise TMPinvInputError("replace_value must be None or a number.")
    if bounds is None:
        bounds = (None, None)
    if isinstance(bounds, np.ndarray):
        bounds = bounds.tolist()
    if (isinstance(bounds, sq) and len(bounds) == 2 and
        all(v is None or isinstance(v, numbers.Real) for v in bounds)):
        bounds = [tuple(bounds)] * n_cells             # replicate (low, high)
    elif isinstance(bounds, sq):                       # normalize bounds
        # one pair or one per cell (an empty sequence is rejected)
        if len(bounds) != 1 and len(bounds) != n_cells:
            raise TMPinvInputError(f"Bounds length {len(bounds)} does not "
                                   f"match number of variables {n_cells}.")
        elif len(bounds) == 1:
            bounds = list(bounds) * n_cells            # replicate (low, high)
    else:
        raise TMPinvInputError("bounds must be None, a (low, high) pair, or "
                               "a sequence of (low, high) pairs.")
    try:                                               # unbounded side: None
        # float() drops the imaginary part of a NumPy complex scalar with
        # a ComplexWarning (only a Python complex raises a TypeError)
        if any(np.iscomplexobj(v) for lh in bounds for v in lh):
            raise TMPinvInputError("bounds must be real, not complex.")
        bounds = [(None if l is None or np.isnan(l) or l == -np.inf
                        else float(l),
                   None if h is None or np.isnan(h) or h == np.inf
                        else float(h)) for l, h in bounds]
    except (TypeError, ValueError):
        raise TMPinvInputError("bounds must be None, a (low, high) pair, or "
                               "a sequence of (low, high) pairs.")
    if any(l is not None and h is not None and l > h or
           l is not None and np.isinf(l) or h is not None and np.isinf(h)
           for l, h in bounds):
        raise TMPinvInputError("bounds must satisfy low ≤ high.")

    # (zero_diagonal) Set the bounds of the diagonal cells to (0, 0)
    zero_diagonal = kwargs.get("zero_diagonal", False)
    if isinstance(zero_diagonal, str):
        if zero_diagonal != "exact":
            raise TMPinvInputError("zero_diagonal must be True, False or "
                                   "'exact'.")
        for k in range(min(m, p)):
            l, h = bounds[k * p + k]
            if (l is not None and l > 0) or (h is not None and h < 0):
                raise TMPinvInputError("zero_diagonal='exact' requires "
                                       "bounds that admit 0 on the "
                                       "diagonal.")
            bounds[k * p + k] = (0.0, 0.0)
    elif (isinstance(zero_diagonal, np.ndarray) or
          not isinstance(zero_diagonal, (bool, np.bool_, numbers.Real)) or
          not _float(zero_diagonal) or
          np.isnan(float(zero_diagonal))):
        # e.g. 10**400, which has no float value for np.isnan
        raise TMPinvInputError("zero_diagonal must be True, False or "
                               "'exact'.")

    # (result) Estimate the table with the bounds enforced by CLSP
    kw     = {k: v for k, v in kwargs.items() if k not in {"zero_diagonal"}}
    result = TMPinvSolve(*args, bounds=(bounds if any(l is not None or
                                                      h is not None
                                                      for l, h in bounds)
                                        else None),
                         zero_diagonal=(False
                                        if isinstance(zero_diagonal,
                                                      str)
                                        else bool(zero_diagonal)),
                         tolerance=tolerance,
                         iteration_limit=iteration_limit,
                         cond_tolerance=cond_tolerance,
                         **kw)

    # (result) Replace the cells of unconverged fits and out-of-bound cells
    x        = result.x.reshape(-1, 1)
    x_lb     = np.array([l if l is not None else -np.inf
                         for l, _ in bounds]).reshape(-1, 1)
    x_ub     = np.array([h if h is not None else np.inf
                         for _, h in bounds]).reshape(-1, 1)
    replaced = (result.replaced.reshape(-1, 1) |
                (x < x_lb - tolerance) | (x > x_ub + tolerance)).reshape(
                result.x.shape)
    if kwargs.get("symmetric", False):
        replaced = replaced | replaced.T               # mirror cells too
    if replace_value is None:
        replaced = np.zeros_like(replaced)
    else:
        result.x = result.x.copy()
        result.x[replaced] = replace_value
    result.replaced = replaced
    # a replaced cell is not a settled one (converged=True with 9 cells of
    # NaN, as a block fit of the last sweep did not converge)
    if not result.full and replaced.any():
        result.converged         = False
        result.check["residual"] = np.nan

    return result

def _norm(v):
    """
    Return ‖v‖₂, scaled by max |v| (np.linalg.norm overflowed to inf for
    entries above 1.3e154 and underflowed to 0 below 1e-154); 0 for an
    empty or all-zero `v`.
    """
    s = np.max(np.abs(v), initial=0.0)
    return float(s * np.linalg.norm(v / s)) if s > 0.0 else 0.0

def _terms(x, b_row, b_col, cells, vals):
    """
    Return the terms |b_k| + Σ |x_ij| of the row totals, the column totals
    and the known values (flat cells `cells`, values `vals`) of `x`.
    """
    a = np.abs(x)
    return (np.abs(b_row.ravel()) + a.sum(axis=1),
            np.abs(b_col.ravel()) + a.sum(axis=0),
            np.abs(vals) + a.ravel()[cells])

def _residuals(x, b_row, b_col, cells, vals):
    """
    Return the residuals of the row totals, the column totals and the
    known values of `x`.
    """
    return (x.sum(axis=1) - b_row.ravel(), x.sum(axis=0) - b_col.ravel(),
            x.ravel()[cells] - vals)

def _scale(x, b_row, b_col, cells, vals):
    """
    Return the scale of each cell for the stopping rule of the sweeps:
    max(|x_ij|, the smallest terms of its row, column and known values).

    A cell enters its row, its column and its known values; a change
    within tolerance of the smallest of them meets each of them to its
    own scale (a cell of 1e-3 in a row of 1 is held to 1, a cell of 1 in
    a row of 1 next to a row of 1e8 is held to 1, not to 1e8). Cells
    that tend to 0 keep the scale of their row or column.
    """
    m, p                = x.shape
    t_row, t_col, t_val = _terms(x, b_row, b_col, cells, vals)
    s                   = np.minimum(t_row[:, None], t_col[None, :])
    if cells.size:                                     # repeated: smallest
        s_val = np.full(m * p, np.inf)
        np.minimum.at(s_val, cells, t_val)
        s     = np.minimum(s, s_val.reshape(m, p))
    return np.maximum(np.abs(x), s)

def _floor(x, f_b):
    """
    Return the rounding floor 30·eps·max(‖b‖₂, max |x|) of the sweeps.

    The block fits round the totals minus the other blocks and their own
    rows at the scale of the largest of them, and the rounding error of a
    cell of 1e8 reaches the small cells of its rows and columns through
    the next block fits; 30·eps·f is the floor of the row check of CLSP.
    It scales with the units (a table in units of 1e-9 does not stop
    after one sweep), and is 0 for an all-zero table.
    """
    return 30.0 * np.finfo(float).eps * max(f_b, np.max(np.abs(x),
                                                        initial=0.0))

def _ratio(d, t, fl):
    """
    Return max d_k / (t_k + fl), the largest change or residual `d` in
    units of its tolerance `t` + `fl` (0 for none, inf for a nonzero d
    with a zero tolerance).
    """
    tol = t + fl
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(tol > 0.0, d / np.where(tol > 0.0, tol, 1.0),
                     np.where(d > 0.0, np.inf, 0.0))
    return float(np.max(r, initial=0.0))

def _contraction(steps, t):
    """
    Return the factor q by which the last three steps of the sweeps (a
    list of arrays) contract, or nan if they do not contract steadily.

    Each step is measured by the root mean square of its cells in units
    of their tolerances `t` (of the last sweep, so that a cell that tends
    to 0 does not shrink its own unit); q is steady if 0.5 ≤ q < 1 and
    the two ratios differ by at most 0.25·(1 - q), which bounds the error
    of q/(1 - q) by about a quarter.
    """
    if len(steps) < 3:
        return np.nan
    c = [np.sqrt(np.mean(np.square(np.where(t > 0.0, d / np.where(
         t > 0.0, t, 1.0), 0.0)))) for d in steps]
    if c[0] <= 0.0 or c[1] <= 0.0:
        return np.nan
    q, q_1 = c[2] / c[1], c[1] / c[0]
    return (q if 0.5 <= q < 1.0 and abs(q - q_1) <= 0.25 * (1.0 - q)
            else np.nan)

def _check(x, b_row, b_col, cells, vals, tol, f_b):
    """
    Return the largest residual of a total or known value of `x` in units
    of its tolerance (≤ 1: met; nan for a cell of NaN) and whether the
    row and column totals agree.

    The tolerance of an equation is sqrt(tol)·(its terms), as the row
    check of CLSP, plus 4 times the tolerances of the stopping rule of
    its cells, 4·Σ (tol·s_ij + floor): a settled cell lies within about
    one of them of the fit, or within q/(1 - q) ≤ 4 of them if its own
    contraction q ≤ 0.8 is slower than the one measured (with
    sqrt(tol)·(terms) + floor alone, a zero row of cells ≥ 0, whose
    terms are about 0, gave a false warning on 6 of 20 consistent
    tables; with 1·Σ, the largest ratio on 401 settled consistent
    tables was 1.6). The totals agree if their sums differ by at most
    the smallest tolerance of a total: the least-squares fit then misses
    no total by more than that difference (if the bounds and known
    values admit a table that meets all totals but one).
    """
    t_row, t_col, t_val = _terms(x, b_row, b_col, cells, vals)
    t_x   = 4.0 * (tol * _scale(x, b_row, b_col, cells, vals) +
                   _floor(x, f_b))
    tol_k = np.concatenate([np.sqrt(tol) * t_row + t_x.sum(axis=1),
                            np.sqrt(tol) * t_col + t_x.sum(axis=0),
                            np.sqrt(tol) * t_val + t_x.ravel()[cells]])
    e     = np.abs(np.concatenate(_residuals(x, b_row, b_col, cells, vals)))
    agree = (abs(b_row.sum() - b_col.sum()) <=
             np.min(tol_k[:b_row.size + b_col.size]))
    return (np.nan if np.isnan(e).any() else _ratio(e, tol_k, 0.0)), agree

def _numeric(x, name):
    """
    Return `x` (array_like) as a float64 array.

    A TMPinvInputError is raised for non-numeric, ragged or complex input,
    for masked entries and dates or times (also inside lists, tuples and
    object arrays), for a list or object array that contains itself and
    for a failing conversion method of `x`.
    """
    try:
        _leaves(x, name)                               # at any depth
        # a date or time would give days or seconds since 1970
        if np.asarray(x).dtype.kind in "mM":
            raise TMPinvInputError(f"{name} must be numeric, not a date or "
                                   f"time (convert it to numbers "
                                   f"explicitly).")
        # a complex number would drop the imaginary part
        if np.iscomplexobj(x):
            raise TMPinvInputError(f"{name} must be real, not complex.")
        return np.asarray(x, dtype=np.float64)
    except TMPinvInputError:
        raise
    except (TypeError, ValueError, OverflowError):
        raise TMPinvInputError(f"{name} must be a numeric array (not "
                               f"ragged).")
    except Exception as e:
        # e.g. a RuntimeError of its __array__
        raise TMPinvInputError(f"{name} could not be converted to a "
                               f"numeric array ({type(e).__name__}: "
                               f"{e}).") from e

def _leaves(x, name):
    """
    Check the entries of `x` at any depth (lists, tuples, object arrays).

    np.asarray() converts such entries one by one, so that a masked 99
    would become 99 and a datetime64 its days since 1970. A
    TMPinvInputError is therefore raised for a masked entry (np.ma), a date
    or time (datetime64, timedelta64, datetime.date, .time, .timedelta) and
    a list or object array that contains itself. Arrays of a numeric dtype
    are not walked; a container repeated without a cycle is walked once.
    """
    when  = (np.datetime64, np.timedelta64, datetime.date, datetime.time,
             datetime.timedelta)
    stack = [(x, False)]
    # ids of the open (on the current path) and of the walked containers
    path  = set()
    seen  = set()
    while stack:
        v, leave = stack.pop()
        # all entries of v are walked: v leaves the path
        if leave:
            path.discard(id(v))
            continue
        if v is np.ma.masked or (isinstance(v, np.ndarray) and
                                 np.ma.is_masked(v)):
            raise TMPinvInputError(f"{name} must not contain masked "
                                   f"(missing) values.")
        if isinstance(v, when) or (isinstance(v, np.ndarray) and
                                   v.dtype.kind in "mM"):
            raise TMPinvInputError(f"{name} must be numeric, not a date or "
                                   f"time (convert it to numbers "
                                   f"explicitly).")
        if isinstance(v, np.ndarray) and v.dtype == object:
            items = v.ravel().tolist()                 # entries, not rows
        elif isinstance(v, (list, tuple)):
            items = v
        else:
            continue
        if id(v) in path:                              # inside itself
            raise TMPinvInputError(f"{name} must not contain itself (a "
                                   f"cyclic list or array).")
        if id(v) not in seen:                          # [a, a]: walk a once
            path.add(id(v))
            seen.add(id(v))
            stack.append((v, True))
            stack.extend((e, False) for e in items)

def _flag(x, name):
    """
    Return `x` as a bool if it is True or False (also a NumPy boolean or
    the integer 0 or 1); otherwise raise a TMPinvInputError. A string such
    as "no" is rejected: it is truthy in Python, but FALSE for isTRUE() in
    the R port.
    """
    if (isinstance(x, (bool, np.bool_)) or
        (isinstance(x, numbers.Integral) and x in (0, 1))):
        return bool(x)
    raise TMPinvInputError(f"{name} must be True or False.")

def _block(i, n):
    """
    Return the block index `i` as an int if it is a scalar, finite whole
    number in 0..n-1; otherwise raise a TMPinvInputError, also for bools,
    strings, lists, complex numbers and functions, which int() would
    convert or reject with a TypeError.
    """
    # nan, inf: False; no float(), which overflows for a Fraction(10**400)
    if (isinstance(i, (bool, np.bool_)) or
        not isinstance(i, numbers.Real) or
        not 0 <= i <= n - 1 or i != int(i)):
        raise TMPinvInputError(f"i must be in 0..{n - 1} for reduced model.")
    return int(i)

def _whole(x, name):
    """
    Return `x` as an int if it is a scalar, finite, positive whole number;
    otherwise raise a TMPinvInputError.
    """
    if (isinstance(x, (bool, np.bool_)) or
        not isinstance(x, numbers.Real) or
        not _float(x) or not np.isfinite(float(x)) or
        x < 1 or x != int(x)):
        raise TMPinvInputError(f"{name} must be a positive whole number.")
    return int(x)

def _totals(x, name):
    """
    Return the totals `x` as a 1-D float64 array if `x` is a scalar, a
    vector or a matrix of one row or one column; otherwise raise a
    TMPinvInputError (e.g. for a 2 × 2 × 2 array, which would be flattened
    into 8 totals).
    """
    a = _numeric(x, name)
    if a.ndim > 2 or (a.ndim == 2 and min(a.shape) > 1):
        raise TMPinvInputError(f"{name} must be a vector (or a matrix of one "
                               f"row or column), got shape {a.shape}.")
    return a.ravel()

def _cells(m, p):
    """
    Return the number of cells m·p if an array of m·p elements can be
    indexed; otherwise (e.g. for i = 1e300) raise a TMPinvInputError
    instead of numpy's OverflowError.
    """
    if m * p > np.iinfo(np.intp).max:
        raise TMPinvInputError(f"i and j are too large: the table would "
                               f"have more than {np.iinfo(np.intp).max} "
                               f"cells.")
    return m * p

def _float(x):
    """
    Return True if `x` can be stored as a float64 value (NaN and inf
    included); False for integers too large for a float (e.g. 10**400).
    """
    try:
        float(x)
        return True
    except (TypeError, ValueError, OverflowError):
        return False
# an extra line to even the total number
