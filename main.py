#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun).

Method
------
1. Split active from inactive (floor) readings: in log space the floor sits
   below the operating level, separated by a multiplicative gap. A gap
   counts when its lower side is well below the series median and either
   the gap is large (>= 4x) or the two clusters interleave in time (a
   floor recurs throughout the series, a step does not). No such gap means
   the whole series is active.
2. Rules A/B first: fewer than 15 active readings, or an active span under
   14 days, means insufficient_data.
3. Remove isolated glitches (a single reading far above both neighbours)
   for baseline work only; glitches still count for rules A/B.
4. Bin the clean active readings (~60 time bins, at most 5 days wide)
   and take per-bin medians, then smooth with a +/-3 day rolling median.
   This averages out daily and weekly cycles and brief transients while
   keeping steps, rises and spikes.
5. Classify from the smoothed series: a single mid-series peak that
   recovers toward the start level is spike_recovery (a repeating peak is
   a cycle, not a spike); an end level clearly above the start level is
   a change; otherwise no_change. Rise vs step is decided by how much
   better a line fits the post-split region than a constant, plus a
   significant fitted rise.
6. Onset: a flat-plus-quadratic breakpoint for a rise; for a step, the
   two-mean split refined on the raw readings, or a ramp-aware fit when
   the jump at the split is small (a finite ramp's start), with a gap
   midpoint when the transition falls in a sampling gap; the rising-edge
   crossing for a spike.
7. Confirmation: a change needs >= 6 readings spanning >= 10 days before
   onset and >= 7 readings spanning >= 14 days after it; a tail-only
   departure of 2-5 elevated readings at the very end (rule C) is
   insufficient_data.

Standard library only, deterministic, no network, no clock.
"""

from bisect import bisect_left
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")

SMOOTH_DAYS = 3.0


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _mad_scale(xs, center):
    """Robust scale: 1.4826 * median absolute deviation from center."""
    if not xs:
        return 0.0
    return 1.4826 * median([abs(x - center) for x in xs])


def split_floor(ts, vs):
    """Return (active_t, active_v): readings above the floor level.

    The floor is the low cluster separated from the operating level by a
    multiplicative gap in log space. A gap counts when its lower side is
    below half the series median, the gap is at least 1.4x, and either the
    gap is at least 4x or the two clusters' time ranges overlap (a floor
    recurs through the series; a step's pre-level does not). The largest
    such gap wins. No qualifying gap -> all active.
    """
    n = len(vs)
    if n == 0:
        return ts, vs
    med = median(vs)
    order = sorted(range(n), key=lambda i: math.log10(max(vs[i], 1e-12)))
    logs = [math.log10(max(vs[i], 1e-12)) for i in order]
    best_gap = 0.0
    best_i = -1
    for i in range(n - 1):
        lo = 10.0 ** logs[i]
        if lo >= med / 2.0:
            continue
        gap = logs[i + 1] - logs[i]
        if gap < 0.15:
            continue
        # time ranges of the two clusters
        low_t = [ts[j] for j in order[:i + 1]]
        high_t = [ts[j] for j in order[i + 1:]]
        overlap = min(low_t) < max(high_t) and max(low_t) > min(high_t)
        if gap < 0.6 and not overlap:
            continue
        if gap > best_gap:
            best_gap = gap
            best_i = i
    if best_i < 0:
        return ts, vs
    cut = 10.0 ** logs[best_i]
    act = [(t, v) for t, v in zip(ts, vs) if v > cut]
    if len(act) < 4:
        return ts, vs
    return [a[0] for a in act], [a[1] for a in act]


def flag_glitches(ts, vs):
    """Mark isolated single readings far above both neighbours."""
    n = len(vs)
    bad = [False] * n
    if n < 3:
        return bad
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        neigh = [vs[j] for j in range(lo, hi) if j != i]
        if not neigh:
            continue
        m = median(neigh)
        if m <= 0:
            continue
        if vs[i] > 3.0 * m and vs[i] > m + 4.0 * _mad_scale(neigh, m):
            if max(neigh) < 1.6 * min(neigh) + 1e-12:
                bad[i] = True
    return bad


def bin_series(ts, vs, target_bins=60):
    """Bin clean readings into ~target_bins time bins; per-bin medians.

    Returns (bin_t, bin_v) with bin_t the median time of each bin.
    """
    n = len(ts)
    if n == 0:
        return [], []
    span = ts[-1] - ts[0]
    if span <= 0:
        return [ts[0]], [median(vs)]
    # bins at most 5 days wide: on a 3,650-day span the onset must still
    # be localisable to within the raw-refinement window below
    width = min(span / target_bins, 5.0)
    nb = int(span / width) + 1
    if nb > 730:
        width = span / 730.0
        nb = 730
    bins = [[] for _ in range(nb)]
    btimes = [[] for _ in range(nb)]
    for t, v in zip(ts, vs):
        k = int((t - ts[0]) / width)
        if k >= nb:
            k = nb - 1
        bins[k].append(v)
        btimes[k].append(t)
    bt, bv = [], []
    for k in range(nb):
        if bins[k]:
            bt.append(median(btimes[k]))
            bv.append(median(bins[k]))
    return bt, bv


def smooth_time(bt, bv, half_days=SMOOTH_DAYS):
    """Rolling median over bins within +/-half_days; >= 3 bins per window."""
    m = len(bv)
    if m == 0:
        return []
    out = []
    for i in range(m):
        lo = i
        while lo > 0 and bt[i] - bt[lo - 1] <= half_days:
            lo -= 1
        hi = i
        while hi < m - 1 and bt[hi + 1] - bt[i] <= half_days:
            hi += 1
        # widen to at least 3 bins when the series is sparse
        while hi - lo + 1 < 3 and (lo > 0 or hi < m - 1):
            if lo > 0 and (hi >= m - 1 or bt[i] - bt[lo - 1] <=
                           bt[hi + 1] - bt[i]):
                lo -= 1
            elif hi < m - 1:
                hi += 1
            else:
                break
        out.append(median(bv[lo:hi + 1]))
    return out


def _fit_line(xs, ys):
    """Least-squares line; returns (slope, intercept)."""
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, my
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return b, my - b * mx


def classify(ts, vs):
    """Return (label, onset_time or None)."""
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    # 1. active vs floor
    ta, va = split_floor(ts, vs)
    # 2. rules A and B (full active set, glitches included)
    if len(ta) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    # 3. glitches out for baseline work
    bad = flag_glitches(ta, va)
    ct = [t for t, b in zip(ta, bad) if not b]
    cv = [v for v, b in zip(va, bad) if not b]
    if len(ct) < 10:
        ct, cv = ta, va
    # 4. binned + smoothed baseline
    bt, bv = bin_series(ct, cv)
    s = smooth_time(bt, bv)
    m = len(bt)
    if m < 4:
        return "no_change", None
    span = bt[-1] - bt[0]
    diffs = [abs(s[j + 1] - s[j]) for j in range(m - 1)]
    noise_s = 1.4826 * median(diffs) / 1.4142 if diffs else 0.0
    if noise_s <= 0:
        noise_s = 1e-9
    # start level: the lower of the first two quarter-span medians. A brief
    # transient can only push a level up, never down, so the lower of the
    # two early windows is the pre-change level.
    t0, t1 = bt[0], bt[-1]
    q1 = [v for t, v in zip(bt, s) if t < t0 + 0.25 * span]
    q2 = [v for t, v in zip(bt, s)
          if t0 + 0.25 * span <= t < t0 + 0.5 * span]
    l_start = median(q1)
    if q2:
        l_start = min(l_start, median(q2))
    l_end = median([v for t, v in zip(bt, s) if t >= t1 - 0.25 * span])
    l_peak = max(s)
    i_peak = s.index(l_peak)
    t_peak = bt[i_peak]

    label = None
    onset = None
    # 5a. spike: a single mid-series peak that recovers toward the start
    if l_start > 0:
        peak_gain = l_peak - l_start
        recovered = l_peak - l_end
        if (peak_gain > max(0.25 * l_start, 4.0 * noise_s)
                and recovered > max(0.35 * peak_gain, 3.0 * noise_s,
                                    0.15 * l_start)
                and 0.08 * span < t_peak - bt[0] < 0.92 * span):
            # the elevation must be one event, multi-day, multi-reading,
            # with a rising edge (not a transient that starts at its peak)
            thr = l_start + 0.6 * peak_gain
            runs = []
            j = 0
            while j < m:
                if s[j] > thr:
                    a = j
                    while j < m and s[j] > thr:
                        j += 1
                    runs.append((a, j - 1))
                else:
                    j += 1
            if len(runs) == 1:
                a, b = runs[0]
                e_span = bt[b] - bt[a]
                if e_span >= 1.0 and b - a + 1 >= 2:
                    # raw readings inside the event: must span >= 2 days,
                    # hold >= 4 elevated readings, and rise to the peak
                    # (a restart transient starts at its peak and decays).
                    # Look back 4 days before the run: the rising edge
                    # sits below the run threshold.
                    ev = [(t, v) for t, v in zip(ct, cv)
                          if bt[a] - 4.0 <= t <= bt[b] + 1.0
                          and v >= l_start + 0.5 * peak_gain]
                    if (ev and ev[-1][0] - ev[0][0] >= 2.0
                            and len(ev) >= 4):
                        peak_v = max(v for _, v in ev)
                        t_peak_raw = max(t for t, v in ev if v == peak_v)
                        if (ev[0][1] < 0.85 * peak_v
                                and t_peak_raw - ev[0][0] >= 0.5):
                            label = "spike_recovery"
                            onset = _spike_onset(bt, s, l_start, l_peak)
    # 5b. end change: rise or step
    if label is None and l_start > 0:
        end_gain = l_end - l_start
        if end_gain > max(0.14 * l_start, 3.0 * noise_s):
            # transition point from a two-mean split of the smoothed series
            k0 = _split_index(s)
            # rise vs step: a line fits the post-split region far better
            # than a constant when the level keeps rising, and barely
            # better when it plateaus. Require both a good line fit and a
            # significant fitted rise, so a step with a small post-step
            # drift (or a tiny post region) is not called a rise.
            xs = bt[k0:]
            ys = s[k0:]
            sc = _sse_const(ys)
            sl = _sse_line(xs, ys)
            ratio = sl / sc if sc > 0 else 1.0
            slope, _icpt = _fit_line(xs, ys)
            slope_total = slope * (xs[-1] - xs[0]) if len(xs) > 1 else 0.0
            post_level = median(ys)
            if (ratio < 0.5
                    and slope_total > max(0.08 * post_level,
                                          2.0 * noise_s)):
                label = "sustained_rise"
                onset = _flat_quad_onset(bt, s)
            else:
                label = "step_stable"
                onset = _step_onset_combined(ct, cv, bt[k0], end_gain)
    if label is None:
        # no shape change found; check rule C before calling it no_change
        if _rule_c(ta, va, bad, ct, cv, noise_s):
            return "insufficient_data", None
        return "no_change", None
    # 6. confirmation: enough readings on both sides of the onset
    if onset is None:
        return "no_change", None
    pre = [t for t in ta if t < onset]
    post = [t for t in ta if t >= onset]
    ok_pre = len(pre) >= 6 and (pre[-1] - pre[0] >= 10.0 if len(pre) > 1
                                 else False)
    ok_post = (len(post) >= 7
               and (post[-1] - post[0] >= 14.0 if len(post) > 1 else False))
    if not (ok_pre and ok_post):
        return "insufficient_data", None
    onset = min(max(onset, ts[0]), ts[-1])
    return label, onset


def _split_index(s):
    """Index k minimising the two-median SSE of the smoothed series.

    Prefix sums make each candidate O(1); a plain loop would be O(m^2),
    which is too slow for a 3,650-day span (~2,400 bins).
    """
    m = len(s)
    ps = [0.0]
    pq = [0.0]
    for x in s:
        ps.append(ps[-1] + x)
        pq.append(pq[-1] + x * x)

    def sse(lo, hi):
        cnt = hi - lo
        if cnt <= 0:
            return 0.0
        tot = ps[hi] - ps[lo]
        return (pq[hi] - pq[lo]) - tot * tot / cnt

    best_k, best_e = -1, float("inf")
    for k in range(2, m - 1):
        e = sse(0, k) + sse(k, m)
        if e < best_e:
            best_e, best_k = e, k
    return best_k if best_k >= 0 else m // 2


def _step_onset_raw(ct, cv, approx_t):
    """Refine the step onset on the raw clean readings near approx_t.

    Prefix sums make each candidate split O(1); a plain loop would be
    O(w^2) in the window size, which is too slow for dense sampling.
    """
    win = [(t, v) for t, v in zip(ct, cv) if abs(t - approx_t) <= 15.0]
    if len(win) < 4:
        win = list(zip(ct, cv))
    wt = [w[0] for w in win]
    wv = [w[1] for w in win]
    ps = [0.0]
    pq = [0.0]
    for x in wv:
        ps.append(ps[-1] + x)
        pq.append(pq[-1] + x * x)

    def sse(lo, hi):
        cnt = hi - lo
        if cnt <= 0:
            return 0.0
        tot = ps[hi] - ps[lo]
        return (pq[hi] - pq[lo]) - tot * tot / cnt

    n = len(wv)
    best_k, best_e = -1, float("inf")
    for k in range(1, n):
        e = sse(0, k) + sse(k, n)
        if e < best_e:
            best_e, best_k = e, k
    if best_k <= 0:
        return approx_t
    return 0.5 * (wt[best_k - 1] + wt[best_k])


def _solve3(mat):
    """Solve a 3x3 linear system (augmented rows) by elimination."""
    n = 3
    m = [row[:] for row in mat]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / m[r][r]
    return x


def _flat_quad_onset(bt, s):
    """Breakpoint of a flat-before / quadratic-after fit on the smoothed
    series. A rise is often curved (accelerating or slowing), so a
    quadratic fits the post-onset part far better than a line; the
    breakpoint lands at the rise start. Prefix sums make it O(m)."""
    m = len(s)
    if m < 8:
        return bt[0]
    span = bt[-1] - bt[0]
    if span <= 0:
        return bt[0]
    u = [(t - bt[0]) / span for t in bt]
    pu = [0.0]
    pu2 = [0.0]
    pu3 = [0.0]
    pu4 = [0.0]
    py = [0.0]
    puy = [0.0]
    pu2y = [0.0]
    py2 = [0.0]
    for ui, yi in zip(u, s):
        pu.append(pu[-1] + ui)
        pu2.append(pu2[-1] + ui * ui)
        pu3.append(pu3[-1] + ui ** 3)
        pu4.append(pu4[-1] + ui ** 4)
        py.append(py[-1] + yi)
        puy.append(puy[-1] + ui * yi)
        pu2y.append(pu2y[-1] + ui * ui * yi)
        py2.append(py2[-1] + yi * yi)

    def seg(lo, hi):
        return (pu[hi] - pu[lo], pu2[hi] - pu2[lo], pu3[hi] - pu3[lo],
                pu4[hi] - pu4[lo], py[hi] - py[lo], puy[hi] - puy[lo],
                pu2y[hi] - pu2y[lo], py2[hi] - py2[lo])

    best_k, best_e = -1, float("inf")
    for k in range(3, m - 3):
        n1 = k
        sy1 = py[k]
        sse1 = py2[k] - sy1 * sy1 / n1
        su, su2, su3, su4, sy, suy, su2y, sy2 = seg(k, m)
        n2 = m - k
        mat = [[n2, su, su2, sy],
               [su, su2, su3, suy],
               [su2, su3, su4, su2y]]
        beta = _solve3(mat)
        if beta is None:
            continue
        sse2 = sy2 - (beta[0] * sy + beta[1] * suy + beta[2] * su2y)
        e = sse1 + sse2
        if e < best_e:
            best_e, best_k = e, k
    if best_k < 0:
        return bt[0]
    return 0.5 * (bt[best_k - 1] + bt[best_k])


def _transition_onset(ct, cv, approx_t):
    """Ramp-aware onset on the raw clean readings: constant L1, a linear
    ramp of duration D, constant L2. Grids over the onset and D; onsets
    with a near-best fit collapse to their midpoint, which covers a
    transition inside a sampling gap. If the reading before the best
    onset is far away, the transition is in that gap: its midpoint.
    Prefix sums make every candidate O(1), so dense sampling stays fast."""
    win = [(t, v) for t, v in zip(ct, cv) if abs(t - approx_t) <= 25.0]
    if len(win) < 4:
        win = list(zip(ct, cv))
    wt = [w[0] for w in win]
    wv = [w[1] for w in win]
    n = len(wv)
    pv = [0.0]
    pv2 = [0.0]
    pt = [0.0]
    pt2 = [0.0]
    ptv = [0.0]
    for t, v in zip(wt, wv):
        pv.append(pv[-1] + v)
        pv2.append(pv2[-1] + v * v)
        pt.append(pt[-1] + t)
        pt2.append(pt2[-1] + t * t)
        ptv.append(ptv[-1] + t * v)

    def const_sse(lo, hi):
        cnt = hi - lo
        if cnt <= 0:
            return 0.0
        tot = pv[hi] - pv[lo]
        return (pv2[hi] - pv2[lo]) - tot * tot / cnt

    def const_mean(lo, hi):
        cnt = hi - lo
        return (pv[hi] - pv[lo]) / cnt if cnt > 0 else 0.0

    def ramp_sse(oi, ri, o, dur, l1, l2):
        """SSE of the linear ramp l1 -> l2 over [o, o+dur) on readings
        oi..ri-1, via the expanded square and prefix sums."""
        m = ri - oi
        if m <= 0 or dur <= 0:
            return 0.0
        sv = pv[ri] - pv[oi]
        sv2 = pv2[ri] - pv2[oi]
        st = pt[ri] - pt[oi]
        st2 = pt2[ri] - pt2[oi]
        stv = ptv[ri] - ptv[oi]
        d = (l2 - l1) / dur
        a = sv2 - 2.0 * l1 * sv + m * l1 * l1
        b = stv - o * sv - l1 * st + m * l1 * o
        c = st2 - 2.0 * o * st + m * o * o
        return a - 2.0 * d * b + d * d * c

    durs = (0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0)
    results = []
    for oi in range(n):
        o = wt[oi]
        for dur in durs:
            ri = bisect_left(wt, o + dur, oi, n)
            l1 = const_mean(0, oi)
            l2 = const_mean(ri, n)
            e = const_sse(0, oi) + const_sse(ri, n)
            e += ramp_sse(oi, ri, o, dur, l1, l2)
            results.append((e, o))
    if not results:
        return approx_t
    best = min(e for e, _ in results)
    cands = [o for e, o in results if e <= best * 1.05 + 1e-12]
    o = 0.5 * (min(cands) + max(cands))
    before = [t for t in wt if t < o]
    after = [t for t in wt if t >= o]
    if before and after and after[0] - before[-1] > 3.0:
        return 0.5 * (before[-1] + after[0])
    return o


def _step_onset_combined(ct, cv, approx_t, gain):
    """Step onset: the two-mean split finds an abrupt jump exactly, the
    ramp-aware fit finds a finite ramp's start. Pick by the abrupt jump
    at the split onset: a large jump means the split is the onset (a
    pre-step drift does not move it); a small jump means it is a ramp."""
    o_step = _step_onset_raw(ct, cv, approx_t)
    before = [t for t in ct if t < o_step]
    after = [t for t in ct if t >= o_step]
    if before and after and after[0] - before[-1] > 3.0:
        return 0.5 * (before[-1] + after[0])
    o_ramp = _transition_onset(ct, cv, approx_t)
    if abs(o_step - o_ramp) <= 2.0:
        return o_step
    idx = [i for i, t in enumerate(ct) if t >= o_step]
    if not idx:
        return o_ramp
    j = idx[0]
    pre3 = cv[max(0, j - 3):j]
    post3 = cv[j:j + 3]
    if len(pre3) >= 2 and len(post3) >= 2:
        jump = median(post3) - median(pre3)
        if jump > 0.40 * gain:
            return o_step
    return o_ramp


def _sse_const(ys):
    n = len(ys)
    if n == 0:
        return 0.0
    mu = sum(ys) / n
    return sum((y - mu) ** 2 for y in ys)


def _sse_line(xs, ys):
    n = len(xs)
    if n < 3:
        return _sse_const(ys)
    b, a = _fit_line(xs, ys)
    return sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))


def _spike_onset(bt, s, l_start, l_peak):
    """First crossing of start + 30% of the peak gain, on the rising edge."""
    thr = l_start + 0.30 * (l_peak - l_start)
    for i in range(1, len(bt)):
        if s[i - 1] <= thr < s[i]:
            if s[i] > s[i - 1]:
                f = (thr - s[i - 1]) / (s[i] - s[i - 1])
                return bt[i - 1] + f * (bt[i] - bt[i - 1])
            return bt[i]
    return bt[0]


def _rule_c(ta, va, bad, ct, cv, noise_s):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated active readings (glitches excluded), recent enough.

    Returns True when rule C fires.
    """
    if len(ct) < 6:
        return False
    cut = max(3, int(0.6 * len(ct)))
    base = median(cv[:cut])
    if base <= 0:
        return False
    thr = base + max(3.0 * noise_s, 0.20 * base)
    tail = 0
    for v in reversed(cv):
        if v > thr:
            tail += 1
        else:
            break
    if tail < 2 or tail > 5:
        return False
    # the tail must not be decaying like a restart transient
    tail_vals = cv[-tail:]
    if tail >= 3 and tail_vals[0] > tail_vals[-1] * 1.25:
        return False
    # the tail level must not be a return to an earlier high regime
    early = cv[:cut]
    early_hi = sorted(early)[int(0.9 * len(early))]
    if median(tail_vals) < early_hi * 1.15:
        return False
    # time condition: full active timestamps (glitches included)
    t_last = ta[-1]
    first_tail_t = ct[-tail]
    pre = [t for t in ta if t < first_tail_t]
    if not pre:
        return False
    midpoint = 0.5 * (pre[-1] + first_tail_t)
    return (t_last - midpoint) < 7.0


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    if onset is not None:
        onset = round(float(onset), 4)
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        process_file(os.path.join(in_dir, fn),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
