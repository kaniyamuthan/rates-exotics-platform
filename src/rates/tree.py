"""Bermudan swaption pricing on a Hull-White trinomial tree.

We build a recombining trinomial tree for the auxiliary process x (dx = -a x dt
+ sigma dW, x(0)=0) using the standard Hull-White branching probabilities, and
recover the short rate at each node via r = x + alpha(t). At each exercise date
we value the underlying swap in closed form (HW bonds) and take
max(exercise, continuation); elsewhere we roll the continuation value back.

A single-exercise tree reproduces the Jamshidian European price, which is the
built-in correctness check (see tests/).
"""

from __future__ import annotations

import numpy as np

from .hull_white import HullWhite


def bermudan_swaption_tree(
    hw: HullWhite,
    pay_times,
    taus,
    strike,
    exercise_dates,
    payer=True,
    steps_per_year=24,
):
    """Price a Bermudan swaption on a Hull-White trinomial tree.

    Parameters
    ----------
    hw : calibrated HullWhite model
    pay_times, taus : the underlying swap's full fixed-leg schedule
    strike : fixed rate
    exercise_dates : sorted list of exercise times (years)
    payer : pay-fixed if True
    steps_per_year : tree time resolution
    """
    a, sigma = hw.a, hw.sigma
    pay_times = np.asarray(pay_times, dtype=float)
    taus = np.asarray(taus, dtype=float)
    T_end = pay_times[-1]
    last_ex = max(exercise_dates)

    N = int(round(last_ex * steps_per_year))
    dt = last_ex / N
    dx = sigma * np.sqrt(3.0 * dt)
    M = -a * dt
    j_max = int(np.ceil(0.184 / (a * dt)))

    # map exercise dates to step indices
    ex_steps = set(int(round(e / dt)) for e in exercise_dates)

    j_idx = np.arange(-j_max, j_max + 1)

    def swap_exercise_value(t, r):
        # remaining payments strictly after t
        mask = pay_times > t + 1e-9
        rem_T = pay_times[mask]
        rem_tau = taus[mask]
        if rem_T.size == 0:
            return 0.0
        P = hw.bond(t, rem_T, r)
        annuity = np.sum(rem_tau * P)
        float_pv = 1.0 - hw.bond(t, T_end, r)
        fixed_pv = strike * annuity
        payer_val = float_pv - fixed_pv
        return payer_val if payer else -payer_val

    # terminal layer: at the last exercise step, continuation is 0
    V = np.zeros_like(j_idx, dtype=float)
    t_last = N * dt
    r_last = j_idx * dx + hw.alpha(t_last)
    ex_val = np.array([swap_exercise_value(t_last, r) for r in r_last])
    V = np.maximum(ex_val, 0.0)

    # branch probabilities (vectorised over j)
    def probs_standard(j):
        jM = j * M
        j2M2 = (j * M) ** 2
        pu = 1.0 / 6.0 + (j2M2 + jM) / 2.0
        pm = 2.0 / 3.0 - j2M2
        pd = 1.0 / 6.0 + (j2M2 - jM) / 2.0
        return pu, pm, pd

    for i in range(N - 1, -1, -1):
        t = i * dt
        jr = min(i, j_max)
        r_nodes = j_idx * dx + hw.alpha(t)
        disc = np.exp(-r_nodes * dt)
        Vnew = np.zeros_like(V)
        for j in range(-jr, jr + 1):
            idx = j + j_max
            if abs(j) < j_max:
                pu, pm, pd = probs_standard(j)
                up = V[idx + 1]
                mid = V[idx]
                dn = V[idx - 1]
                cont = disc[idx] * (pu * up + pm * mid + pd * dn)
            elif j == j_max:  # down-branching at the top
                jM = j * M
                j2M2 = (j * M) ** 2
                pu = 7.0 / 6.0 + (j2M2 + 3.0 * jM) / 2.0
                pm = -1.0 / 3.0 - j2M2 - 2.0 * jM
                pd = 1.0 / 6.0 + (j2M2 + jM) / 2.0
                cont = disc[idx] * (pu * V[idx] + pm * V[idx - 1] + pd * V[idx - 2])
            else:  # j == -j_max, up-branching at the bottom
                jM = j * M
                j2M2 = (j * M) ** 2
                pu = 1.0 / 6.0 + (j2M2 - jM) / 2.0
                pm = -1.0 / 3.0 - j2M2 + 2.0 * jM
                pd = 7.0 / 6.0 + (j2M2 - 3.0 * jM) / 2.0
                cont = disc[idx] * (pu * V[idx] + pm * V[idx + 1] + pd * V[idx + 2])

            if i in ex_steps:
                ex = swap_exercise_value(t, r_nodes[idx])
                Vnew[idx] = max(ex, cont)
            else:
                Vnew[idx] = cont
        V = Vnew

    return float(V[j_max])  # value at the root node (j=0)
