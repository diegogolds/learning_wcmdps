"""
wcmdp.py
========

Code for the numerical experiments of

    D. Goldsztajn and K. Avrachenkov,
    "Learning near-optimal policies for weakly coupled Markov decision processes".

Notation and array conventions (indices start at 0 in Python)
--------------------------------------------------------------
    S, A, p          number of states, actions and resources.
    P[a, i, j]       transition probability p(j | i, a)               shape (A, S, S)
    r[i, a]          mean reward r(i, a)                              shape (S, A)
    E[a, i, k]       resource-k consumption E(a)(i, k)                shape (A, S, p)
    f[k]             resource-k budget per process and time step      shape (p,)
    x[i]             state frequency vector (an element of X)         shape (S,)
    y[i, a]          state-action frequency vector (an element of Y)  shape (S, A)

Action 0 is the passive action: E[0] must be identically zero.

Main objects and functions (paper reference in brackets)
---------------------------------------------------------
    SingleProcessProblem            problem data                               [Sec. 2]
    RewardDistribution & subclasses distribution of R(i, a) given r(i, a)      [Sec. 2]
    generate_samples                samples Psi_k(j|i,a), Upsilon_k(i,a)       [Sec. 2.1]
    nested_estimates                estimated problems for increasing m        [Sec. 2.1]
    solve_lp_relaxation             linear program relaxation (7)              [Def. 3.1]
    sample_tiebreaker               tiebreaker q                               [Def. 4.3]
    tiebreaker_solution             y^q (13)                                   [Def. 4.3]
    lambda_tau                      lambda_m and tau_m with tunable constants  [(14), (18), Def. 4.5]
    lambda_threshold                diagnostic: largest lambda allowed in Lemma 7.4 [Lemma 7.4]
    perturbed_lp_relaxation         y_hat from (15) and (16)                   [Def. 4.5]
    FluidControl                    mean-field control (base class)            [Def. 2.2]
    guiding_fluid_control           guiding / estimated fluid control          [Def. 3.3, 4.1]
    round_control                   admissible control by rounding (8)         [Eq. (8)]
    simulate                        n weakly coupled processes, recursion (6)  [Sec. 2.4]
    expected_average_reward         Monte Carlo estimate of the gain           [Def. 2.3]
    mean_field_gain                 gain of the mean-field (n = infinity) system [Thm. 3.5]

The last section of the file implements the ID policy of Hong et al. (2025), Zhang et al.
(2026) and Wu et al. (2026), used for comparison; it is independent of everything above.

    single_armed_policy             pi(a | i) from a solution of (7)
    IDPolicy                        the policy itself (fixed identifiers)
    id_policy_from_estimates        the learned version of Wu et al. (2026), Section 3.2
    id_initial_states               initial states of the n processes in identifier order
    simulate_id_policy              simulation of the n processes under the ID policy
    expected_average_reward_id      Monte Carlo estimate of its gain
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from math import gcd

import numpy as np
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components
from scipy.stats import t as student_t

__all__ = [
    "RewardDistribution", "DeterministicRewards", "GaussianRewards", "BernoulliRewards",
    "UniformRewards", "CustomRewards",
    "SingleProcessProblem", "random_problem", "example_7_3", "is_unichain_aperiodic",
    "Samples", "generate_samples", "nested_estimates",
    "solve_lp_relaxation", "sample_tiebreaker", "tiebreaker_solution",
    "lambda_tau", "lambda_threshold", "PerturbedLPResult", "perturbed_lp_relaxation",
    "FluidControl", "GuidingFluidControl", "guiding_fluid_control",
    "AdmissibleControl", "round_control",
    "SimulationResult", "simulate", "GainEstimate", "expected_average_reward",
    "mean_field_gain", "estimated_fluid_control", "estimated_admissible_control",
    "single_armed_policy", "IDPolicy", "id_policy_from_estimates", "id_initial_states",
    "IDSimulationResult", "simulate_id_policy", "IDGainEstimate", "expected_average_reward_id",
]


def _as_rng(rng):
    """Accept a numpy Generator, an integer seed or None."""
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


# =============================================================================
# Reward distributions
# =============================================================================

class RewardDistribution:
    """
    A family of reward distributions parametrized by the mean r(i, a).

    To define a new distribution, subclass this class and implement
    ``sample(rng, means)``, which must return an array with the same shape as
    ``means`` containing one independent sample of R(i, a) per entry, where the
    entry of ``means`` is the mean r(i, a). Alternatively, use ``CustomRewards``.

    ``sum_samples(rng, means, counts)`` returns, for each entry, the sum of
    ``counts`` independent samples. The default implementation draws all the
    samples; subclasses may override it with an exact faster formula.
    """

    name = "generic"

    def sample(self, rng, means):
        raise NotImplementedError

    def sum_samples(self, rng, means, counts):
        means = np.asarray(means, dtype=float)
        counts = np.asarray(counts, dtype=np.int64)
        flat_means, flat_counts = means.ravel(), counts.ravel()
        draws = self.sample(rng, np.repeat(flat_means, flat_counts))
        index = np.repeat(np.arange(flat_means.size), flat_counts)
        sums = np.bincount(index, weights=draws, minlength=flat_means.size)
        return sums.reshape(means.shape)

    def check_means(self, means):
        """Raise an error if the means are not compatible with the distribution."""

    def __repr__(self):
        return f"{type(self).__name__}()"


class DeterministicRewards(RewardDistribution):
    """R(i, a) = r(i, a) with probability one."""

    name = "deterministic"

    def sample(self, rng, means):
        return np.array(means, dtype=float, copy=True)

    def sum_samples(self, rng, means, counts):
        return np.asarray(counts) * np.asarray(means, dtype=float)


class GaussianRewards(RewardDistribution):
    """R(i, a) ~ Normal(r(i, a), sigma^2)."""

    name = "gaussian"

    def __init__(self, sigma=1.0):
        if sigma < 0:
            raise ValueError("sigma must be nonnegative")
        self.sigma = float(sigma)

    def sample(self, rng, means):
        means = np.asarray(means, dtype=float)
        return means + self.sigma * rng.standard_normal(means.shape)

    def sum_samples(self, rng, means, counts):
        means = np.asarray(means, dtype=float)
        counts = np.asarray(counts)
        return counts * means + self.sigma * np.sqrt(counts) * rng.standard_normal(means.shape)

    def __repr__(self):
        return f"GaussianRewards(sigma={self.sigma})"


class BernoulliRewards(RewardDistribution):
    """R(i, a) = scale * Bernoulli(r(i, a) / scale); requires 0 <= r(i, a) <= scale."""

    name = "bernoulli"

    def __init__(self, scale=1.0):
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.scale = float(scale)

    def check_means(self, means):
        means = np.asarray(means)
        if np.any(means < 0) or np.any(means > self.scale):
            raise ValueError(f"BernoulliRewards requires 0 <= r(i,a) <= {self.scale}")

    def sample(self, rng, means):
        means = np.asarray(means, dtype=float)
        return self.scale * (rng.random(means.shape) < means / self.scale)

    def sum_samples(self, rng, means, counts):
        means = np.asarray(means, dtype=float)
        return self.scale * rng.binomial(np.asarray(counts), means / self.scale)

    def __repr__(self):
        return f"BernoulliRewards(scale={self.scale})"


class UniformRewards(RewardDistribution):
    """R(i, a) ~ Uniform[r(i, a) - half_width, r(i, a) + half_width]."""

    name = "uniform"

    def __init__(self, half_width=0.5):
        self.half_width = float(half_width)

    def sample(self, rng, means):
        means = np.asarray(means, dtype=float)
        return means + self.half_width * (2.0 * rng.random(means.shape) - 1.0)

    def __repr__(self):
        return f"UniformRewards(half_width={self.half_width})"


class CustomRewards(RewardDistribution):
    """
    Reward distribution given by a user-supplied function ``sampler(rng, means)``
    returning one sample per entry of ``means``. Example (exponential rewards):

        CustomRewards(lambda rng, m: rng.exponential(m), name="exponential")
    """

    def __init__(self, sampler, name="custom"):
        self.sampler = sampler
        self.name = name

    def sample(self, rng, means):
        means = np.asarray(means, dtype=float)
        return np.asarray(self.sampler(rng, means), dtype=float).reshape(means.shape)

    def __repr__(self):
        return f"CustomRewards(name={self.name!r})"


# =============================================================================
# Single-process problem
# =============================================================================

def is_unichain_aperiodic(M, tol=0.0):
    """
    True if the stochastic matrix M has a single closed (recurrent) class and this
    class is aperiodic. Used to check Assumption 3.4 for P_bar.
    """
    adjacency = np.asarray(M) > tol
    n_comp, labels = connected_components(adjacency, directed=True, connection="strong")
    closed = [c for c in range(n_comp)
              if not adjacency[np.ix_(labels == c, labels != c)].any()]
    if len(closed) != 1:
        return False
    nodes = np.flatnonzero(labels == closed[0])
    sub = adjacency[np.ix_(nodes, nodes)]
    # Period of an irreducible class: gcd of level[u] + 1 - level[v] over edges u -> v,
    # where level is the BFS distance from an arbitrary node.
    level = -np.ones(len(nodes), dtype=int)
    level[0] = 0
    queue = [0]
    while queue:
        u = queue.pop(0)
        for v in np.flatnonzero(sub[u]):
            if level[v] < 0:
                level[v] = level[u] + 1
                queue.append(v)
    period = 0
    for u, v in zip(*np.nonzero(sub)):
        period = gcd(period, int(level[u] + 1 - level[v]))
    return period == 1


class SingleProcessProblem:
    """
    Data of the single-process problem: transition probabilities, mean rewards,
    reward distribution and resource allocation constraints.

    Parameters
    ----------
    P : array (A, S, S), P[a, i, j] = p(j | i, a).
    r : array (S, A), r[i, a] = mean reward.
    E : array (A, S, p) (or (A, S) if p = 1), E[a, i, k] = consumption of resource k.
    f : array (p,) (or scalar if p = 1), budgets per process and time step.
    rewards : RewardDistribution, distribution of R(i, a); deterministic by default.
    name : optional label.
    """

    def __init__(self, P, r, E, f, rewards=None, name=None, check=True):
        P = np.array(P, dtype=float)
        r = np.array(r, dtype=float)
        E = np.array(E, dtype=float)
        f = np.atleast_1d(np.array(f, dtype=float))
        if E.ndim == 2:
            E = E[:, :, None]
        self.P, self.r, self.E, self.f = P, r, E, f
        self.rewards = rewards if rewards is not None else DeterministicRewards()
        self.name = name
        if check:
            self.validate()

    # --- dimensions -----------------------------------------------------------
    @property
    def S(self):
        return self.P.shape[1]

    @property
    def A(self):
        return self.P.shape[0]

    @property
    def p(self):
        return self.f.size

    @property
    def P_bar(self):
        """Average of the matrices P(a) (Assumption 3.4)."""
        return self.P.mean(axis=0)

    def validate(self, tol=1e-9):
        A, S = self.A, self.S
        if self.P.shape != (A, S, S):
            raise ValueError(f"P must have shape (A, S, S), got {self.P.shape}")
        if self.r.shape != (S, A):
            raise ValueError(f"r must have shape (S, A) = {(S, A)}, got {self.r.shape}")
        if self.E.shape != (A, S, self.p):
            raise ValueError(f"E must have shape (A, S, p) = {(A, S, self.p)}, got {self.E.shape}")
        if np.any(self.P < -tol) or np.max(np.abs(self.P.sum(axis=2) - 1)) > tol:
            raise ValueError("each P[a, i, :] must be a probability vector")
        if np.any(self.E < 0):
            raise ValueError("E must have nonnegative entries")
        if np.any(self.E[0] != 0):
            raise ValueError("action 0 must be passive: E[0] must be zero")
        if np.any(self.f <= 0):
            raise ValueError("f must have strictly positive entries")
        self.rewards.check_means(self.r)

    def satisfies_assumption_3_4(self):
        return is_unichain_aperiodic(self.P_bar)

    satisfies_assumption_2_4 = satisfies_assumption_3_4      # former name, kept for older notebooks

    def with_rewards(self, rewards, name=None):
        """Same problem with another reward distribution (same means r)."""
        return SingleProcessProblem(self.P, self.r, self.E, self.f, rewards=rewards,
                                    name=name or self.name)

    def with_estimates(self, P_hat, r_hat, name=None):
        """Same constraints and reward distribution, estimated P and r."""
        return SingleProcessProblem(P_hat, r_hat, self.E, self.f, rewards=self.rewards,
                                    name=name, check=False)

    def __repr__(self):
        label = f"{self.name!r}, " if self.name else ""
        return (f"SingleProcessProblem({label}S={self.S}, A={self.A}, p={self.p}, "
                f"rewards={self.rewards!r})")


def example_7_3(rewards=None):
    """The problem of Example 7.3 (states 1, 2 -> indices 0, 1)."""
    P0 = np.array([[2, 2], [3, 1]]) / 4
    P1 = np.array([[1, 3], [1, 3]]) / 4
    r = np.array([[0, 3], [0, 1]], dtype=float)          # r[i, a]
    E = np.zeros((2, 2, 1))
    E[1, :, 0] = [3, 1]                                   # 3 y(1,1) + y(2,1) <= 3/2
    return SingleProcessProblem(np.stack([P0, P1]), r, E, [1.5], rewards=rewards,
                                name="Example 7.3")


def random_problem(S, A, p=1, rng=None, rewards=None, density=1.0, budget=0.5,
                   reward_range=(0.0, 1.0), max_tries=1000, name=None):
    """
    Random single-process problem.

    * Entries of P(a) are independent Uniform[0, 1], each set to zero with
      probability 1 - density (at least one nonzero entry per row), and the rows
      are normalized. Instances are redrawn until Assumption 3.4 holds.
    * r(i, a) ~ Uniform(reward_range).
    * E(0) = 0 and E(a)(i, k) ~ Uniform[0, 1] for a >= 1.
    * f = budget * (resource usage of an optimal solution of the problem without
      resource constraints), so that the constraints are binding when budget < 1.
    """
    rng = _as_rng(rng)
    for _ in range(max_tries):
        P = rng.random((A, S, S))
        if density < 1.0:
            mask = rng.random((A, S, S)) < density
            empty_rows = ~mask.any(axis=2)
            a_idx, i_idx = np.nonzero(empty_rows)
            mask[a_idx, i_idx, rng.integers(S, size=a_idx.size)] = True
            P = P * mask
        P /= P.sum(axis=2, keepdims=True)
        if is_unichain_aperiodic(P.mean(axis=0)):
            break
    else:
        raise RuntimeError("could not generate an instance satisfying Assumption 3.4")
    low, high = reward_range
    r = low + (high - low) * rng.random((S, A))
    E = rng.random((A, S, p))
    E[0] = 0.0
    y_unconstrained, _ = _solve_lp(P, r.ravel(), None, None)
    usage = np.einsum("ia,aik->k", y_unconstrained, E)
    fallback = E[1:].mean(axis=(0, 1)) if A > 1 else np.ones(p)
    f = budget * np.where(usage > 1e-12, usage, fallback)
    return SingleProcessProblem(P, r, E, f, rewards=rewards, name=name)


# =============================================================================
# Samples (Section 2.1)
# =============================================================================

def _sample_next_states(P_row, size, rng):
    """Inverse-transform sampling; states with zero probability are never drawn."""
    cdf = np.cumsum(P_row)
    cdf /= cdf[-1]
    return np.searchsorted(cdf, rng.random(size), side="right")


@dataclass
class Samples:
    """
    Samples of Section 2.1.

    next_states[i, a, k] is the state reached in the (k+1)-th sample from (i, a), so
    Psi_{k+1}(j | i, a) = 1{next_states[i, a, k] == j}.  rewards[i, a, k] = Upsilon_{k+1}(i, a).
    """

    next_states: np.ndarray   # (S, A, m) integers
    rewards: np.ndarray       # (S, A, m) floats

    @property
    def m(self):
        return self.next_states.shape[2]

    def bernoulli(self, k):
        """The vectors Psi_k(. | i, a) as an array (S, A, S), k = 1, ..., m."""
        S = self.next_states.shape[0]
        return np.eye(S, dtype=int)[self.next_states[:, :, k - 1]]

    def estimate(self, problem, m=None):
        """Estimated problem (P_hat, r_hat) using the first m samples (default: all)."""
        m = self.m if m is None else int(m)
        S, A = problem.S, problem.A
        counts = np.zeros((S, A, S))
        for i in range(S):
            for a in range(A):
                counts[i, a] = np.bincount(self.next_states[i, a, :m], minlength=S)
        P_hat = counts.transpose(1, 0, 2) / m
        r_hat = self.rewards[:, :, :m].mean(axis=2)
        return problem.with_estimates(P_hat, r_hat, name=f"estimate (m={m})")


def generate_samples(problem, m, rng=None):
    """Generate m samples of the next state and reward for each (i, a) (Section 2.1)."""
    rng = _as_rng(rng)
    S, A = problem.S, problem.A
    next_states = np.empty((S, A, m), dtype=np.int64)
    for i in range(S):
        for a in range(A):
            next_states[i, a] = _sample_next_states(problem.P[a, i], m, rng)
    means = np.broadcast_to(problem.r[:, :, None], (S, A, m))
    rewards = problem.rewards.sample(rng, means)
    return Samples(next_states, rewards)


def nested_estimates(problem, m_values, rng=None):
    """
    Estimated problems for an increasing list of sample sizes m_1 < m_2 < ...,
    computed from a single nested sequence of samples (the estimate for m_k uses the
    first m_k samples). The samples are not stored: transition counts are drawn from
    multinomial distributions and reward sums from ``rewards.sum_samples``, which is
    equivalent in distribution to drawing the samples one by one. This makes very
    large m feasible.

    Returns a list of SingleProcessProblem with the estimates P_hat and r_hat.
    """
    rng = _as_rng(rng)
    m_values = [int(m) for m in m_values]
    if any(m2 <= m1 for m1, m2 in zip(m_values, m_values[1:])) or m_values[0] < 1:
        raise ValueError("m_values must be a strictly increasing list of positive integers")
    S, A = problem.S, problem.A
    P_rows = problem.P.transpose(1, 0, 2).reshape(S * A, S)       # row (i, a)
    counts = np.zeros((S * A, S), dtype=np.int64)
    reward_sums = np.zeros((S, A))
    current = 0
    estimates = []
    for m in m_values:
        k = m - current
        counts += rng.multinomial(np.full(S * A, k), P_rows)
        reward_sums += problem.rewards.sum_samples(rng, problem.r, np.full((S, A), k))
        current = m
        P_hat = (counts / m).reshape(S, A, S).transpose(1, 0, 2)
        estimates.append(problem.with_estimates(P_hat, reward_sums / m,
                                                name=f"estimate (m={m})"))
    return estimates


# =============================================================================
# Linear programs (Definitions 3.1, 4.3 and 4.5)
# =============================================================================

def _lp_constraints(P, E, f):
    """Equality and inequality constraints of (7) for the variable y flattened as i*A + a."""
    A, S, _ = P.shape
    balance = P.transpose(2, 1, 0).reshape(S, S * A)               # row j, column (i, a)
    balance = balance - np.kron(np.eye(S), np.ones((1, A)))
    A_eq = np.vstack([balance, np.ones((1, S * A))])
    b_eq = np.concatenate([np.zeros(S), [1.0]])
    if E is None:
        return A_eq, b_eq, None, None
    A_ub = E.transpose(2, 1, 0).reshape(E.shape[2], S * A)         # row k, column (i, a)
    return A_eq, b_eq, A_ub, np.asarray(f, dtype=float)


def _linprog(*args, **kwargs):
    """
    scipy.optimize.linprog with one retry. In some degenerate linear programs the presolve of
    HiGHS wrongly reports infeasibility (a numerical artifact: the same program is solved when the
    presolve is switched off), so an "infeasible" status is checked again without presolve.
    Genuinely infeasible programs are still reported as such.
    """
    res = linprog(*args, **kwargs)
    if res.status == 2:
        retry = dict(kwargs)
        retry["options"] = {**(kwargs.get("options") or {}), "presolve": False}
        res2 = linprog(*args, **retry)
        if res2.status == 0:
            return res2
    return res


def _solve_lp(P, objective, E, f, method="highs"):
    """Maximize objective . y subject to the constraints of (7). Returns (y, value)."""
    A, S, _ = P.shape
    A_eq, b_eq, A_ub, b_ub = _lp_constraints(P, E, f)
    c = -np.asarray(objective, dtype=float).ravel()
    res = _linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=(0, None), method=method)
    if res.status != 0:
        raise RuntimeError(f"linear program failed: {res.message}")
    y = np.clip(res.x, 0.0, None).reshape(S, A)
    return y, float(-res.fun)


def solve_lp_relaxation(problem, objective=None, method="highs"):
    """
    Solve the linear program relaxation (7) for ``problem``.

    By default the objective is r; another objective (array (S, A)) may be given.
    ``method`` is passed to scipy.optimize.linprog ('highs', 'highs-ds' for dual
    simplex, 'highs-ipm' for interior point).

    Returns (y, value): an optimal y (array (S, A)) and the optimal value (g_r for the
    default objective).
    """
    objective = problem.r if objective is None else objective
    return _solve_lp(problem.P, objective, problem.E, problem.f, method=method)


def sample_tiebreaker(S, A, rng=None):
    """Tiebreaker q uniformly distributed on the unit sphere of (R^{S x A}, ||.||_1)."""
    rng = _as_rng(rng)
    z = rng.laplace(size=(S, A))
    return z / np.abs(z).sum()


def tiebreaker_solution(problem, q, method="highs", dual_tol=1e-9):
    """
    y^q in (13): the maximizer of q . y over the solution set Y* of (7).
    Returns (y_q, g_r).

    Y* is described exactly through complementary slackness with an optimal dual
    solution of (7): variables with positive reduced cost are fixed to zero and the
    resource constraints with nonzero dual variables are imposed as equalities. Then
    q . y is maximized over this face.
    """
    S, A = problem.S, problem.A
    A_eq, b_eq, A_ub, b_ub = _lp_constraints(problem.P, problem.E, problem.f)
    res = _linprog(-problem.r.ravel(), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=(0, None), method=method)
    if res.status != 0:
        raise RuntimeError(f"linear program failed: {res.message}")
    g_r = float(-res.fun)
    tol = dual_tol * max(1.0, np.abs(problem.r).max())
    reduced_costs = res.lower.marginals                     # >= 0 for a minimization
    fixed_zero = reduced_costs > tol
    tight = res.ineqlin.marginals < -tol                   # binding with nonzero dual
    bounds = [(0.0, 0.0) if z else (0.0, None) for z in fixed_zero]
    A_eq2 = np.vstack([A_eq, A_ub[tight]])
    b_eq2 = np.concatenate([b_eq, b_ub[tight]])
    A_ub2 = A_ub[~tight] if (~tight).any() else None
    b_ub2 = b_ub[~tight] if (~tight).any() else None
    res2 = _linprog(-np.asarray(q, dtype=float).ravel(), A_ub=A_ub2, b_ub=b_ub2,
                   A_eq=A_eq2, b_eq=b_eq2, bounds=bounds, method=method)
    if res2.status != 0:
        raise RuntimeError(f"linear program over the optimal face failed: {res2.message}")
    y_q = np.clip(res2.x, 0.0, None).reshape(S, A)
    if abs(np.sum(y_q * problem.r) - g_r) > 1e-7 * max(1.0, abs(g_r)):
        raise RuntimeError("y^q is not optimal for (7); try a different dual_tol")
    return y_q, g_r


def lambda_threshold(problem, q, y_q=None, lam_max=1.0, tol=1e-6, method="highs"):
    """
    Diagnostic (uses the TRUE problem data, unknown to the controller): the largest
    lambda in [0, lam_max] such that y^q solves max_{y in P_c} sum_a y(a)[r(a) + lambda q(a)],
    computed by bisection. Lemma 7.4 requires lambda_m <= lambda_q; this function
    returns the largest admissible value, an upper bound for the constant lambda_q.
    """
    if y_q is None:
        y_q, _ = tiebreaker_solution(problem, q, method=method)

    def y_q_optimal(lam):
        objective = problem.r + lam * q
        _, value = solve_lp_relaxation(problem, objective=objective, method=method)
        return np.sum(y_q * objective) >= value - 1e-9 * max(1.0, abs(value))

    if y_q_optimal(lam_max):
        return lam_max
    low, high = 0.0, lam_max
    while high - low > tol:
        mid = (low + high) / 2
        low, high = (mid, high) if y_q_optimal(mid) else (low, mid)
    return low


def lambda_tau(m, option="loglog", c_lambda=1.0, c_tau=1.0, exp=-0.25, tau_scaling="loglog"):
    """
    lambda_m = c_lambda * (log log m)^exp   if option == "loglog"
             = c_lambda * (log m)^exp       if option == "log"
             = c_lambda * m^exp             if option == "lin"
    and, for the threshold,
        tau_m = c_tau * sqrt(log log m / m) / lambda_m^2   if tau_scaling == "loglog"  (Definition 4.5)
              = c_tau / (lambda_m^2 * sqrt(m))             if tau_scaling == "sqrt"    (Theorem 4.8)
    Theorem 4.7 uses option="loglog", c_lambda=1, exp=-(2*alpha-1)/4 and tau_scaling="loglog".
    The experiments of Section 5 use Theorem 4.8: option="loglog", c_lambda=1, exp=-1,
    c_tau=1/10 and tau_scaling="sqrt". Conditions (14) and (18) require exp < 0, and
    exp > -1/4 for "lin". Requires m >= 3.
    """
    m = np.asarray(m, dtype=float)
    if np.any(m < 3):
        raise ValueError("lambda_m and tau_m require m >= 3 (log log m > 0)")
    log = np.log(m)
    loglog = np.log(log)
    if exp >= 0:
        warnings.warn("lambda_m does not approach 0; this choice does not satisfy (14) or (18)")
    if option == "loglog":
        lam = c_lambda * loglog ** exp
    elif option == "log":
        lam = c_lambda * log ** exp
    elif option == "lin":
        lam = c_lambda * m ** exp
        if exp <= -0.25:
            warnings.warn("tau_m does not approach zero; this choice does not satisfy (14) or (18)")
    else:
        raise ValueError('option must be "loglog", "log" or "lin"')
    if tau_scaling == "loglog":
        tau = c_tau * np.sqrt(loglog / m) / lam ** 2
    elif tau_scaling == "sqrt":
        tau = c_tau / (lam ** 2 * np.sqrt(m))
    else:
        raise ValueError('tau_scaling must be "loglog" or "sqrt"')
    if np.any(lam > 1):
        warnings.warn("lambda_m > 1 for some m; this choice does not satisfy (14) or (18)")
    return lam, tau


@dataclass
class PerturbedLPResult:
    """Output of the perturbed linear program relaxation (Definition 4.5)."""

    y_hat: np.ndarray | None     # selected vector of Y_hat (None if Y_hat is empty)
    y_tilde: np.ndarray          # solution of (15)
    lam: float
    tau: float
    distance: float              # ||y_hat - y_tilde||_inf (the minimum over (16) if selection == "closest")
    removed_states: np.ndarray   # states i with x_tilde(i) <= tau
    selection: str = "closest"   # rule used to pick y_hat in Y_hat: "closest" or "feasible"

    @property
    def empty(self):
        return self.y_hat is None


def perturbed_lp_relaxation(estimated_problem, q, lam, tau, method="highs",
                            selection="closest"):
    """
    Definition 4.5.

    1. Solve (15): maximize sum_a y(a) [r_hat(a) + lam q(a)] subject to the
       constraints of (7) with the estimated transition probabilities.
    2. Select y_hat in the set Y_hat of (16), that is, in
           {y in Y : resource constraints, y(i, a) = 0 if x_tilde(i) <= tau,
                     ||y - y_tilde||_inf <= tau}.
       As in (16), y_hat is not required to satisfy the balance equations.
       If Y_hat is empty, y_hat is None. The rule used to select y_hat is:

       selection="closest" (default): the point of Y_hat closest to y_tilde in the
           maximum norm. One linear program: minimize t subject to |y - y_tilde| <= t
           and the other constraints. If the minimum exceeds tau, Y_hat is empty.
           ``distance`` in the result is this minimum (inf if the constraints other
           than the last one cannot be satisfied).
       selection="feasible": any point of Y_hat, as returned by the solver. One
           feasibility problem (zero objective) with |y - y_tilde| <= tau imposed as
           bounds. ``distance`` is then ||y_hat - y_tilde||_inf for the point found
           (nan if Y_hat is empty).
    """
    if selection not in ("closest", "feasible"):
        raise ValueError(f"selection must be 'closest' or 'feasible', not {selection!r}")
    S, A = estimated_problem.S, estimated_problem.A
    objective = estimated_problem.r + lam * np.asarray(q)
    y_tilde, _ = solve_lp_relaxation(estimated_problem, objective=objective, method=method)
    x_tilde = y_tilde.sum(axis=1)
    removed = np.flatnonzero(x_tilde <= tau)

    nv = S * A
    E = estimated_problem.E
    resource_rows = E.transpose(2, 1, 0).reshape(E.shape[2], nv)
    if selection == "closest":
        # Variables z = (y flattened, t). Minimize t subject to |y - y_tilde| <= t.
        c = np.zeros(nv + 1)
        c[-1] = 1.0
        identity = np.eye(nv)
        ones_col = np.ones((nv, 1))
        A_ub = np.vstack([np.hstack([identity, -ones_col]),
                          np.hstack([-identity, -ones_col]),
                          np.hstack([resource_rows, np.zeros((E.shape[2], 1))])])
        b_ub = np.concatenate([y_tilde.ravel(), -y_tilde.ravel(), estimated_problem.f])
        A_eq = np.append(np.ones(nv), 0.0)[None, :]
        bounds = [(0.0, 1.0)] * nv + [(0.0, None)]
    else:
        # Variables y only, zero objective, |y - y_tilde| <= tau as bounds on y.
        c = np.zeros(nv)
        A_ub = resource_rows
        b_ub = estimated_problem.f
        A_eq = np.ones((1, nv))
        lower = np.maximum(0.0, y_tilde.ravel() - tau)
        upper = np.minimum(1.0, y_tilde.ravel() + tau)
        bounds = list(zip(lower, upper))
    b_eq = [1.0]
    for i in removed:
        for a in range(A):
            bounds[i * A + a] = (0.0, 0.0)
    res = _linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                  method=method)
    if res.status == 2:                       # infeasible
        distance = np.inf if selection == "closest" else np.nan
        return PerturbedLPResult(None, y_tilde, lam, tau, distance, removed, selection)
    if res.status != 0:
        raise RuntimeError(f"linear program failed: {res.message}")
    y_hat = np.clip(res.x[:nv], 0.0, None).reshape(S, A)
    y_hat[removed] = 0.0
    if selection == "closest":
        distance = float(res.x[-1])
        if distance > tau + 1e-12:
            return PerturbedLPResult(None, y_tilde, lam, tau, distance, removed, selection)
    else:
        distance = float(np.abs(y_hat - y_tilde).max())
    return PerturbedLPResult(y_hat, y_tilde, lam, tau, distance, removed, selection)


# =============================================================================
# Fluid controls (Definitions 2.2, 3.3, 4.1) and rounding (8)
# =============================================================================

class FluidControl:
    """
    A mean-field control phi: X -> Y (Definition 2.2). Subclasses implement
    ``__call__(x)``, which returns an array (S, A). The constraints E, f are taken
    from ``problem`` (they are known in advance, Section 2.2).
    """

    def __init__(self, problem):
        self.S, self.A = problem.S, problem.A
        self.E, self.f = problem.E, problem.f

    def __call__(self, x):
        raise NotImplementedError

    def check(self, x, tol=1e-9):
        """Check the two conditions in (5) at x."""
        y = self(np.asarray(x, dtype=float))
        consistent = np.allclose(y.sum(axis=1), x, rtol=0.0, atol=tol) and np.all(y >= -tol)
        feasible = np.all(np.einsum("ia,aik->k", y, self.E) <= self.f + tol)
        return bool(consistent and feasible)


class GuidingFluidControl(FluidControl):
    """
    phi(x) = beta(x) y + psi(x - beta(x) x_y)            (Definitions 3.3 and 4.1)

    where x_y = sum_a y(a), beta(x) = min_{i: x_y(i) > 0} x(i) / x_y(i) and
    psi(z)(i, a) = gamma z(i) / |A| + (1 - gamma) z(i) 1{a = 0}.
    """

    def __init__(self, problem, y, support_tol=1e-9):
        super().__init__(problem)
        self.y = np.asarray(y, dtype=float)
        self.x_y = self.y.sum(axis=1)
        self.support = self.x_y > support_tol
        if not self.support.any():
            raise ValueError("y has empty support")
        positive = self.E > 0
        ratios = (self.f[None, None, :] / np.where(positive, self.E, 1.0))[positive]
        self.gamma = float(min(1.0, ratios.min())) if ratios.size else 1.0

    def beta(self, x):
        return float(np.min(x[self.support] / self.x_y[self.support]))

    def psi(self, z):
        out = np.repeat((self.gamma / self.A) * z[:, None], self.A, axis=1)
        out[:, 0] += (1.0 - self.gamma) * z
        return out

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        b = self.beta(x)
        return b * self.y + self.psi(x - b * self.x_y)


def guiding_fluid_control(problem, y, support_tol=1e-9):
    """
    Guiding fluid control of Definition 3.3 built from a state-action frequency
    vector y (a solution y* of (7), or y_hat for the estimated fluid control of
    Definition 4.1). Only the constraints E, f of ``problem`` are used.
    """
    return GuidingFluidControl(problem, y, support_tol=support_tol)


class AdmissibleControl:
    """
    Admissible control obtained from a fluid control by the rounding scheme (8):
        phi_n(x)(i, a) = floor(n phi(x)(i, a)) / n   for a != 0,
        phi_n(x)(i, 0) = x(i) - sum_{a != 0} phi_n(x)(i, a).

    Internally it works with integer counts: ``counts(N)`` maps the vector N = n x of
    numbers of processes per state to the matrix n phi_n(x) of numbers of processes per
    state-action pair. ``__call__(x)`` returns phi_n(x) for x in X_n.
    """

    def __init__(self, fluid_control, n, floor_tol=1e-9):
        self.fluid = fluid_control
        self.n = int(n)
        self.floor_tol = floor_tol

    def counts(self, N):
        N = np.asarray(N, dtype=np.int64)
        n = self.n
        target = n * self.fluid(N / n)
        M = np.floor(target + self.floor_tol).astype(np.int64)
        M[:, 1:] = np.clip(M[:, 1:], 0, None)
        M[:, 0] = N - M[:, 1:].sum(axis=1)
        for i in np.flatnonzero(M[:, 0] < 0):    # only possible through floating-point error
            while M[i, 0] < 0:
                a = 1 + int(np.argmax(M[i, 1:]))
                M[i, a] -= 1
                M[i, 0] += 1
        return M

    def __call__(self, x):
        N = np.rint(self.n * np.asarray(x, dtype=float)).astype(np.int64)
        return self.counts(N) / self.n


def round_control(fluid_control, n, floor_tol=1e-9):
    """Admissible control for n processes obtained by rounding a fluid control as in (8)."""
    return AdmissibleControl(fluid_control, n, floor_tol=floor_tol)


def estimated_fluid_control(estimated_problem, q, lam, tau, method="highs",
                            selection="closest"):
    """
    Step 2 of Section 4 and Definition 4.1: perturbed LP -> estimated fluid control.
    Returns (fluid control or None if Y_hat is empty, PerturbedLPResult).
    The support of y_hat is exact after thresholding, so support_tol = 0.
    ``selection`` is the rule used to pick y_hat in Y_hat (see perturbed_lp_relaxation).
    """
    result = perturbed_lp_relaxation(estimated_problem, q, lam, tau, method=method,
                                     selection=selection)
    if result.empty:
        return None, result
    return guiding_fluid_control(estimated_problem, result.y_hat, support_tol=0.0), result


def estimated_admissible_control(estimated_problem, q, lam, tau, n, method="highs",
                                 selection="closest"):
    """
    Steps 2 and 3 of Section 4: perturbed LP -> estimated fluid control -> rounding.
    Returns (admissible control or None if Y_hat is empty, PerturbedLPResult).
    """
    fluid, result = estimated_fluid_control(estimated_problem, q, lam, tau, method=method,
                                            selection=selection)
    return (None if fluid is None else round_control(fluid, n)), result


# =============================================================================
# Simulation (recursion (6)) and gain estimation (Definition 2.3)
# =============================================================================

def counts_from_frequencies(x, n):
    """
    Number of processes in each state for the state frequency vector x: n x rounded to
    integers adding up to n (largest remainder rule), so that N / n is as close as
    possible to x.
    """
    x = np.asarray(x, dtype=float)
    if np.any(x < 0) or x.sum() <= 0:
        raise ValueError("x must be a state frequency vector")
    x = x / x.sum()
    n = int(n)
    c = np.floor(n * x).astype(np.int64)
    order = np.argsort(-(n * x - c))                   # largest fractional parts first
    deficit = n - int(c.sum())
    if deficit >= 0:
        c[order[:deficit]] += 1
    else:                                              # only possible through floating-point error
        c[order[deficit:]] -= 1
    return c


def _initial_counts(S, n, initial_counts, rng):
    """
    Initial number of processes in each state. If None, each of the n processes starts in
    a state chosen uniformly at random, i.e. the counts are Multinomial(n, (1/S, ..., 1/S)).
    """
    if initial_counts is None:
        return rng.multinomial(n, np.full(S, 1.0 / S)).astype(np.int64)
    counts = np.asarray(initial_counts)
    if (counts.shape != (S,) or np.any(counts < 0) or np.any(counts != np.round(counts))
            or counts.sum() != n):
        raise ValueError(f"initial_counts must be {S} nonnegative integers adding up to n = {n}")
    return counts.astype(np.int64)


@dataclass
class SimulationResult:
    """
    times[t] = t for t = 0, ..., T-1.
    rewards[t]          = sum_{i,a} y(t,i,a) r(i,a), the conditional mean reward per process.
    realized_rewards[t] = (1/n) sum_k R_t(S(t,k), A(t,k)), the realized reward per process
                          (None if not requested).
    x[t, i] = x(t, i), the state frequency vector (None if not requested).
    """

    times: np.ndarray
    rewards: np.ndarray
    realized_rewards: np.ndarray | None
    x: np.ndarray | None
    initial_counts: np.ndarray


def simulate(problem, control, n, initial_counts=None, T=1000, rng=None,
             realized=True, record_trajectory=True):
    """
    Simulate n weakly coupled processes following an admissible control, using the
    recursion (6), during T time steps.

    problem        : SingleProcessProblem with the TRUE transition probabilities and rewards.
    control        : AdmissibleControl for n processes (e.g. from round_control).
    initial_counts : array of S nonnegative integers adding up to n: number of processes
                     in each state at time 0 (see ``counts_from_frequencies``). If None,
                     each process starts in a uniformly random state.
    realized       : if True, also simulate the random rewards R(i, a).

    Returns a SimulationResult (times and instantaneous rewards per process).
    """
    rng = _as_rng(rng)
    if getattr(control, "n", n) != n:
        raise ValueError(f"the control was built for n = {control.n} processes, not {n}")
    S, A = problem.S, problem.A
    N = _initial_counts(S, n, initial_counts, rng)
    initial_counts = N
    P_rows = problem.P.transpose(1, 0, 2).reshape(S * A, S)      # row (i, a)
    r = problem.r
    mean_rewards = np.empty(T)
    realized_rewards = np.empty(T) if realized else None
    xs = np.empty((T, S)) if record_trajectory else None
    for t in range(T):
        M = control.counts(N)
        if record_trajectory:
            xs[t] = N / n
        mean_rewards[t] = np.sum(M * r) / n
        if realized:
            realized_rewards[t] = problem.rewards.sum_samples(rng, r, M).sum() / n
        N = rng.multinomial(M.ravel(), P_rows).sum(axis=0)
    return SimulationResult(np.arange(T), mean_rewards, realized_rewards, xs, initial_counts)


def _mean_ci(values, level=0.95):
    values = np.asarray(values, dtype=float)
    R = values.size
    mean = float(values.mean())
    if R < 2:
        return mean, np.nan
    half = student_t.ppf(0.5 + level / 2, R - 1) * values.std(ddof=1) / np.sqrt(R)
    return mean, float(half)


@dataclass
class GainEstimate:
    """
    Estimate of the gain g_s(phi) (Definition 2.3).
    ``mean`` uses the conditional mean rewards and ``realized_mean`` the realized
    rewards; ``ci`` and ``realized_ci`` are half-widths of confidence intervals across
    replications.
    """

    mean: float
    ci: float
    per_replication: np.ndarray
    realized_mean: float | None
    realized_ci: float | None
    realized_per_replication: np.ndarray | None
    T: int
    burn_in: int
    replications: int
    initial_counts: np.ndarray = field(repr=False)


def expected_average_reward(problem, control, n, initial_counts=None, T=2000,
                            burn_in=None, replications=20, rng=None, realized=True,
                            level=0.95):
    """
    Estimate the expected average reward (gain) of an admissible control by
    simulating the n weakly coupled processes ``replications`` times, averaging the
    rewards over t = burn_in, ..., T-1 in each replication, and averaging across
    replications.

    initial_counts is the number of processes in each state at time 0, as in
    ``simulate``. If None, one random initial condition is drawn (each process starts in
    a uniformly random state) and used in all the replications, so that the estimate
    refers to a single initial condition. The gain depends on the initial states only
    through these counts.
    """
    rng = _as_rng(rng)
    burn_in = T // 5 if burn_in is None else int(burn_in)
    initial_counts = _initial_counts(problem.S, n, initial_counts, rng)
    means = np.empty(replications)
    realized_means = np.empty(replications) if realized else None
    for k in range(replications):
        sim = simulate(problem, control, n, initial_counts=initial_counts, T=T, rng=rng,
                       realized=realized, record_trajectory=False)
        means[k] = sim.rewards[burn_in:].mean()
        if realized:
            realized_means[k] = sim.realized_rewards[burn_in:].mean()
    mean, ci = _mean_ci(means, level)
    if realized:
        r_mean, r_ci = _mean_ci(realized_means, level)
    else:
        r_mean = r_ci = None
    return GainEstimate(mean, ci, means, r_mean, r_ci, realized_means, T, burn_in,
                        replications, initial_counts)


def mean_field_gain(problem, fluid_control, x0=None, T=2000, burn_in=None,
                    return_trajectory=False):
    """
    Gain of the mean-field (n = infinity) system x_{t+1} = L(phi(x_t)) with the TRUE
    transition probabilities, estimated as the average of G(y_t) over
    t = burn_in, ..., T-1. Useful to isolate the effect of the sample size m.
    """
    S = problem.S
    x = np.full(S, 1.0 / S) if x0 is None else np.asarray(x0, dtype=float)
    burn_in = T // 2 if burn_in is None else int(burn_in)
    rewards = np.empty(T)
    xs = np.empty((T, S))
    for t in range(T):
        y = fluid_control(x)
        xs[t] = x
        rewards[t] = np.sum(y * problem.r)
        x = np.einsum("ia,aij->j", y, problem.P)
    gain = float(rewards[burn_in:].mean())
    return (gain, xs, rewards) if return_trajectory else gain


# =============================================================================
# ID policy of Hong et al. (2025), Zhang et al. (2026) and Wu et al. (2026)
# =============================================================================
#
# References
#   [H]  Y. Hong, Q. Xie, Y. Chen, W. Wang, "Unichain and aperiodicity are sufficient for
#        asymptotic optimality of average-reward restless bandits", Mathematics of Operations
#        Research, 2025 (arXiv:2402.05689). The ID policy is Algorithm 3 (equality budget)
#        and Algorithm 6 of Appendix G (inequality budget, the case implemented here).
#   [Z]  X. Zhang, Y. Hong, W. Wang, "Projection-based Lyapunov method for fully
#        heterogeneous weakly-coupled MDPs", Advances in Neural Information Processing
#        Systems 38, 2026 (arXiv:2502.06072). The ID policy for weakly coupled MDPs with
#        several actions and several constraints, and the ID reassignment step (see the
#        note below).
#   [W]  T. Wu, M. Zurek, W. Wang, Q. Xie, "Lyapunov-based sample complexity analysis for
#        weakly-coupled MDPs", The Thirty Ninth Annual Conference on Learning Theory, 2026
#        (arXiv:2606.14095). Sections 3.1 and 3.2 and Algorithm 1 of Appendix C, for weakly
#        coupled MDPs with several actions and several constraints.
#
# The algorithm, section and equation numbers of [H], [Z] and [W] refer to the arXiv versions.
#
# ID reassignment. In the fully heterogeneous setting, [Z] (Algorithm 1) and [W] (Algorithm 2,
# called in line 2 of its Algorithm 1) permute the identifiers before the policy is run, so
# that the cumulative expected consumption of the budgets grows without long flat stretches
# as the identifier increases; otherwise the conforming number would be too sensitive to the
# random sampling of the ideal actions. This step is NOT needed here because the processes
# are homogeneous: all of them have the same expected consumption, so every process qualifies
# at every step of the reassignment algorithm of [W] (the sets D_k contain all processes) and
# the algorithm may return any assignment of identifiers. The code therefore implements
# Algorithm 1 of [W] without line 2, which is the ID policy of [H]; the identifiers are
# assigned to the processes uniformly at random in ``id_initial_states``.
#
# The policy keeps a fixed identifier i = 1, ..., n for each process. At every time step it
# samples an ideal action for each process from the single-armed policy, and lets the
# processes follow their ideal actions in increasing order of identifier for as long as the
# budgets allow; the remaining processes take the passive action. Processes with a small
# identifier therefore follow the single-armed policy more often than processes with a large
# identifier, so the state frequency vector x(t) is NOT a sufficient statistic and the
# simulation has to keep the state of each process. This is why these functions take and
# return a vector of n states instead of the counts used by ``simulate``.
#
# Only the transition probabilities are estimated: in [W] the mean rewards and the resource
# consumptions are known ([W], Section 3.1). See ``id_policy_from_estimates``.


def single_armed_policy(y, tol=1e-9):
    """
    Optimal single-armed policy of a state-action frequency vector y ([W], equation (4)):

        pi(a | i) = y(i, a) / x(i)  if x(i) = sum_a y(i, a) > 0,   pi(a | i) = 1 / A  otherwise.

    Returns an array (S, A) whose rows are probability vectors.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 2:
        raise ValueError(f"y must have shape (S, A), got {y.shape}")
    S, A = y.shape
    x = y.sum(axis=1)
    policy = np.full((S, A), 1.0 / A)
    active = x > tol
    policy[active] = np.clip(y[active], 0.0, None) / x[active, None]
    policy[active] /= policy[active].sum(axis=1, keepdims=True)
    return policy


class _RowSampler:
    """
    Draws from a family of distributions given as the rows of a probability matrix:
    ``sampler(rows, rng)[k]`` is one draw from the distribution ``probabilities[rows[k]]``,
    independently across k.

    The rows are searched in a single sorted array, where row j is shifted by 2 j so that its
    values lie in [2 j, 2 j + 1] and the concatenation is nondecreasing. This costs no array
    of shape (number of draws, number of columns), which matters when n is large.
    """

    def __init__(self, probabilities):
        p = np.asarray(probabilities, dtype=float)
        if p.ndim != 2:
            raise ValueError(f"probabilities must be a matrix, got shape {p.shape}")
        self.n_rows, self.n_cols = p.shape
        cdf = np.cumsum(p, axis=1)
        cdf[:, -1] = 1.0                             # remove the rounding error of the last entry
        self.offsets = 2.0 * np.arange(self.n_rows)
        self.flat = (cdf + self.offsets[:, None]).ravel()

    def __call__(self, rows, rng):
        rows = np.asarray(rows, dtype=np.int64)
        position = np.searchsorted(self.flat, rng.random(rows.size) + self.offsets[rows],
                                   side="right")
        return np.clip(position - rows * self.n_cols, 0, self.n_cols - 1)


class IDPolicy:
    """
    ID policy for n homogeneous processes ([H], Algorithm 6; [Z], Algorithm 2; [W], Algorithm 1).

    The ID reassignment step of [Z] (Algorithm 1) and [W] (Algorithm 2) is not needed because
    the processes are homogeneous; see the note at the beginning of this section.

    Parameters
    ----------
    problem : SingleProcessProblem, used for its resource constraints E and f only. These
        are known in advance (Section 2.2), so the TRUE problem is passed here even when the
        policy is built from estimated data.
    y : array (S, A), solution of the linear program relaxation (7) used to build the
        single-armed policy. Pass a solution of the LP with the estimated transition
        probabilities to obtain the learned policy of [W], Section 3.2.
    n : number of processes.

    The budgets are the constraints of (7) multiplied by n: a set of processes may take the
    actions a(i) only if sum_i E(a(i))(i, k) <= n f(k) for every resource k, which is the
    constraint of [W], equation (32), with f(k) in the role of alpha_k.
    """

    def __init__(self, problem, y, n, tol=1e-9):
        self.n = int(n)
        if self.n < 1:
            raise ValueError("n must be a positive integer")
        self.S, self.A, self.p = problem.S, problem.A, problem.p
        self.y = np.asarray(y, dtype=float)
        self.policy = single_armed_policy(self.y, tol)
        self._ideal = _RowSampler(self.policy)
        self.cost = np.ascontiguousarray(problem.E.transpose(1, 0, 2))      # cost[i, a, k]
        self.budget = self.n * np.asarray(problem.f, dtype=float)           # n f(k)
        # The cumulative consumption is a sequential sum of n nonnegative terms, so it carries
        # a relative rounding error of at most (n - 1) u, where u = 1.1 * 10^-16 is the unit
        # roundoff of double precision (standard worst-case bound for sequential summation);
        # in practice the error is much smaller (about 0.05 n u for random costs).
        # The tolerance 10^-9 n f(k) absorbs it, so that a consumption equal to the budget is
        # not flagged as a violation; this holds in the worst case if (n - 1) u <= 10^-9, i.e.
        # n <= 9 * 10^6, whatever f(k) is. The tolerance also lets through an excess of at most
        # 10^-9 n f(k), which is negligible next to the consumption of a single process when
        # this is of the order of f(k) (about 1% of it for n = 10^7).
        self.budget_tol = 1e-9 * self.budget

    def ideal_actions(self, states, rng):
        """Ideal actions, drawn independently from the single-armed policy ([W], line 4)."""
        return self._ideal(states, rng)

    def conforming_number(self, states, ideal_actions):
        """
        The conforming number N*: the largest number of processes that, taken in increasing
        order of identifier, can all follow their ideal actions without exceeding any budget
        ([W], equation (32)).
        """
        used = np.cumsum(self.cost[states, ideal_actions], axis=0)          # (n, p)
        violated = np.any(used > self.budget + self.budget_tol, axis=1)
        first = int(np.argmax(violated))
        return self.n if not violated[first] else first

    def actions(self, states, rng):
        """
        Actions of the n processes at one time step, and the conforming number N*.
        ``states`` is an array of n states, listed in increasing order of identifier.
        """
        states = np.asarray(states, dtype=np.int64)
        if states.size != self.n:
            raise ValueError(f"expected {self.n} states, got {states.size}")
        actions = self.ideal_actions(states, rng)
        n_star = self.conforming_number(states, actions)
        actions[n_star:] = 0
        return actions, n_star

    def __repr__(self):
        return f"IDPolicy(n={self.n}, S={self.S}, A={self.A}, p={self.p})"


def id_policy_from_estimates(problem, estimated_problem, n, method="highs", tol=1e-9):
    """
    Learned ID policy of the plug-in approach of [W], Sections 3.1-3.2 and C.3: the linear
    program relaxation (7) is solved with the ESTIMATED transition probabilities and the TRUE
    mean rewards and resource constraints, and the single-armed policy is built from the
    solution returned by the solver (no tiebreaker and no perturbation).

    ``estimated_problem`` is an element of the list returned by ``nested_estimates``; only
    its transition probabilities are used.
    """
    plug_in = problem.with_estimates(estimated_problem.P, problem.r,
                                     name=f"plug-in LP of {estimated_problem.name}")
    y_hat, _ = solve_lp_relaxation(plug_in, method=method)
    return IDPolicy(problem, y_hat, n, tol=tol)


def id_initial_states(S, n, initial_counts=None, rng=None):
    """
    States of the n processes at time 0, listed in increasing order of identifier.

    ``initial_counts`` is the number of processes in each state, as in ``simulate``; the
    identifiers are then assigned to the processes uniformly at random, which is the natural
    choice for homogeneous processes. If None, each process starts in a uniformly random
    state.
    """
    rng = _as_rng(rng)
    counts = _initial_counts(S, int(n), initial_counts, rng)
    states = np.repeat(np.arange(S, dtype=np.int64), counts)
    rng.shuffle(states)
    return states


@dataclass
class IDSimulationResult(SimulationResult):
    """Result of ``simulate_id_policy``; ``conforming[t]`` is the conforming number N*_t."""

    conforming: np.ndarray = None


def simulate_id_policy(problem, policy, initial_states, T=1000, rng=None,
                       realized=True, record_trajectory=True):
    """
    Simulate n weakly coupled processes under the ID policy during T time steps.

    problem        : SingleProcessProblem with the TRUE transition probabilities and rewards.
    policy         : IDPolicy for the same n processes.
    initial_states : array of n states in increasing order of identifier (``id_initial_states``).

    Returns an IDSimulationResult. The identifiers are fixed, so the states of the individual
    processes are kept; the cost of a time step is proportional to n.
    """
    rng = _as_rng(rng)
    states = np.array(initial_states, dtype=np.int64, copy=True)
    n = states.size
    if n != policy.n:
        raise ValueError(f"the policy was built for n = {policy.n} processes, not {n}")
    S, A = problem.S, problem.A
    next_state = _RowSampler(problem.P.transpose(1, 0, 2).reshape(S * A, S))
    r = problem.r
    mean_rewards = np.empty(T)
    realized_rewards = np.empty(T) if realized else None
    xs = np.empty((T, S)) if record_trajectory else None
    conforming = np.empty(T, dtype=np.int64)
    initial_counts = np.bincount(states, minlength=S)
    for t in range(T):
        actions, conforming[t] = policy.actions(states, rng)
        pairs = states * A + actions                        # index of the pair (state, action)
        M = np.bincount(pairs, minlength=S * A).reshape(S, A)
        if record_trajectory:
            xs[t] = M.sum(axis=1) / n
        mean_rewards[t] = np.sum(M * r) / n
        if realized:
            realized_rewards[t] = problem.rewards.sum_samples(rng, r, M).sum() / n
        states = next_state(pairs, rng)
    return IDSimulationResult(np.arange(T), mean_rewards, realized_rewards, xs,
                              initial_counts, conforming)


@dataclass
class IDGainEstimate(GainEstimate):
    """Result of ``expected_average_reward_id``; as GainEstimate, plus the conforming numbers."""

    conforming_fraction: float = float("nan")      # average of N*_t / n after the burn-in


def expected_average_reward_id(problem, policy, initial_states=None, initial_counts=None,
                               T=2000, burn_in=None, replications=20, rng=None,
                               realized=True, level=0.95):
    """
    Estimate the gain of the ID policy, as ``expected_average_reward`` does for an admissible
    control. One initial condition (states and identifiers) is drawn and used in every
    replication, so the estimate refers to a single initial condition.
    """
    rng = _as_rng(rng)
    burn_in = T // 5 if burn_in is None else int(burn_in)
    if initial_states is None:
        initial_states = id_initial_states(problem.S, policy.n, initial_counts, rng)
    initial_states = np.asarray(initial_states, dtype=np.int64)
    means = np.empty(replications)
    realized_means = np.empty(replications) if realized else None
    conforming = np.empty(replications)
    for k in range(replications):
        sim = simulate_id_policy(problem, policy, initial_states, T=T, rng=rng,
                                 realized=realized, record_trajectory=False)
        means[k] = sim.rewards[burn_in:].mean()
        conforming[k] = sim.conforming[burn_in:].mean() / policy.n
        if realized:
            realized_means[k] = sim.realized_rewards[burn_in:].mean()
    mean, ci = _mean_ci(means, level)
    if realized:
        r_mean, r_ci = _mean_ci(realized_means, level)
    else:
        r_mean = r_ci = None
    return IDGainEstimate(mean, ci, means, r_mean, r_ci, realized_means, T, burn_in,
                          replications, np.bincount(initial_states, minlength=problem.S),
                          float(conforming.mean()))
