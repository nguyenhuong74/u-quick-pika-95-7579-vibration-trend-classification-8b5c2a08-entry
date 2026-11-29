"""Classify a vibration series and estimate the onset of any change.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR and writes one JSON
line per .out file in MAKEFUN_OUTPUT_DIR, same stem. Standard library only.

Method (all in log space unless noted): separate low inactive "floor"
readings from active readings, drop isolated glitches, then look for a
change with binned medians: a spike (elevated run + recovery), a step
(constant -> constant), or a sustained rise (level keeps climbing).
A change needs enough confirmed readings before and after it; a clear
departure confined to the last few readings is insufficient data.
"""
import bisect
import json
import math
import os


def med(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def find_active(t, v):
    """Indices of active readings. Inactive readings form a tight low
    cluster separated from the rest by a large log gap."""
    y = [math.log(x) for x in v]
    order = sorted(range(len(y)), key=lambda i: y[i])
    sy = [y[i] for i in order]
    # Chain up from the lowest values while gaps stay small, but never
    # past 0.2: above that a dense active distribution would chain the
    # whole low end into the floor cluster.
    j = 0
    while (j + 1 < len(sy) and sy[j + 1] - sy[j] < 0.45
           and sy[j + 1] < math.log(0.2)):
        j += 1
    floor = set()
    if j + 1 < len(sy) and sy[j + 1] - sy[j] >= 0.45:
        low = [order[i] for i in range(j + 1)]
        lowmed = med([v[i] for i in low])
        lt = [t[i] for i in low]
        ht = [t[i] for i in order[j + 1:]]
        overlap = min(max(lt), max(ht)) - max(min(lt), min(ht))
        spanlow = max(lt) - min(lt)
        interleaved = overlap > 0.5 * spanlow and len(low) < 0.8 * len(y)
        if lowmed < 0.2 or interleaved:
            floor = set(low)
    rest = [i for i in range(len(v)) if i not in floor]
    if rest:
        big = med([v[i] for i in rest])
        rt = [t[i] for i in rest]
        for i in rest:
            if v[i] < 0.2 and v[i] < 0.35 * big and min(rt) < t[i] < max(rt):
                floor.add(i)
    return [i for i in range(len(v)) if i not in floor]


def clean_glitches(at, ay):
    """Drop single readings far from both neighbours (neighbours must
    agree with each other, so steps, ramps and spike runs survive)."""
    keep = []
    n = len(at)
    for i in range(n):
        nb = ay[max(0, i - 3):i] + ay[i + 1:i + 4]
        if len(nb) >= 3:
            m = med(nb)
            if abs(ay[i] - m) > 0.7 and max(nb) - min(nb) < 0.5:
                continue
        keep.append(i)
    return keep


def make_bins(at, ay, av):
    span = at[-1] - at[0]
    w = max(2.0, span / 50.0)
    groups = {}
    for i in range(len(at)):
        groups.setdefault(int((at[i] - at[0]) // w), []).append(i)
    bins = []
    for k in sorted(groups):
        idx = groups[k]
        bins.append((med([at[i] for i in idx]), med([ay[i] for i in idx]),
                     med([av[i] for i in idx]), len(idx)))
    return bins


def pref(xs, ys, ws):
    n = len(xs)
    sx = [0.0] * (n + 1)
    sy = [0.0] * (n + 1)
    sxx = [0.0] * (n + 1)
    sxy = [0.0] * (n + 1)
    syy = [0.0] * (n + 1)
    sw = [0.0] * (n + 1)
    for i in range(n):
        sx[i + 1] = sx[i] + ws[i] * xs[i]
        sy[i + 1] = sy[i] + ws[i] * ys[i]
        sxx[i + 1] = sxx[i] + ws[i] * xs[i] * xs[i]
        sxy[i + 1] = sxy[i] + ws[i] * xs[i] * ys[i]
        syy[i + 1] = syy[i] + ws[i] * ys[i] * ys[i]
        sw[i + 1] = sw[i] + ws[i]
    return sx, sy, sxx, sxy, syy, sw


def sse_const(p, a, b):
    sy = p[1]
    syy = p[4]
    sw = p[5]
    w = sw[b] - sw[a]
    if w <= 0:
        return 0.0
    return max(0.0, (syy[b] - syy[a]) - (sy[b] - sy[a]) ** 2 / w)


def wmean(p, a, b):
    sy = p[1]
    sw = p[5]
    w = sw[b] - sw[a]
    return (sy[b] - sy[a]) / w if w else 0.0


def kink_fit(xs, ys, ws, j):
    """Continuous two-line fit: y = a + b*t + c*max(0, t-tau), tau = xs[j].
    Returns (sse, b, c, tau)."""
    n = len(xs)
    tau = xs[j]
    s = [[0.0] * 3 for _ in range(3)]
    r = [0.0] * 3
    for i in range(n):
        phi = (1.0, xs[i], max(0.0, xs[i] - tau))
        w = ws[i]
        for a in range(3):
            r[a] += w * phi[a] * ys[i]
            for b in range(3):
                s[a][b] += w * phi[a] * phi[b]
    aug = [row[:] + [r[i]] for i, row in enumerate(s)]
    for c in range(3):
        piv = max(range(c, 3), key=lambda rr: abs(aug[rr][c]))
        if abs(aug[piv][c]) < 1e-12:
            return 1e18, 0.0, 0.0, tau
        aug[c], aug[piv] = aug[piv], aug[c]
        for rr in range(3):
            if rr != c:
                f = aug[rr][c] / aug[c][c]
                for cc in range(c, 4):
                    aug[rr][cc] -= f * aug[c][cc]
    beta = [aug[i][3] / aug[i][i] for i in range(3)]
    sse = 0.0
    for i in range(n):
        pred = beta[0] + beta[1] * xs[i] + beta[2] * max(0.0, xs[i] - tau)
        sse += ws[i] * (ys[i] - pred) ** 2
    return sse, beta[1], beta[2], tau


def crossing(at, ay, thr, t_from):
    """First time the median of the next 5 readings exceeds thr.
    The window must span at most 12 days, so a median cannot be
    computed across a long gap. Returns the midpoint between that
    reading and the previous one."""
    n = len(at)
    for i in range(n):
        if at[i] < t_from:
            continue
        window = ay[i:i + 5]
        if len(window) >= 3 and at[i + len(window) - 1] - at[i] <= 12.0 \
                and med(window) > thr:
            if i == 0:
                return at[0]
            return 0.5 * (at[i - 1] + at[i])
    return None


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    act = find_active(t, v)
    at = [t[i] for i in act]
    av = [v[i] for i in act]
    ay = [math.log(x) for x in av]
    # Rules A and B take precedence regardless of shape.
    if len(act) < 15 or at[-1] - at[0] < 14:
        return "insufficient_data", None
    keep = clean_glitches(at, ay)
    ct = [at[i] for i in keep]
    cy = [ay[i] for i in keep]
    cv = [av[i] for i in keep]
    if len(keep) < 15 or ct[-1] - ct[0] < 14:
        return "insufficient_data", None
    bins = make_bins(ct, cy, cv)
    xs = [b[0] for b in bins]
    ys = [b[1] for b in bins]
    ws = [min(b[3], 5) for b in bins]
    p = pref(xs, ys, ws)
    nb = len(bins)
    sse0 = sse_const(p, 0, nb)

    def raw_stats(tau):
        pre = [cy[i] for i in range(len(ct)) if ct[i] < tau]
        post = [cy[i] for i in range(len(ct)) if ct[i] >= tau]
        return pre, post

    def confirmed(tau):
        k = bisect.bisect_left(ct, tau)
        if k < 6 or len(ct) - k < 7:
            return False
        return ct[k - 1] - ct[0] >= 10 and ct[-1] - ct[k] >= 14

    # --- Spike: elevated run that recovers toward the earlier baseline.
    # Collect every bin-level candidate, best SSE first, and take the
    # first that also passes the raw-reading checks.
    cands = []
    for j1 in range(1, nb - 2):
        for j2 in range(j1 + 1, nb):
            mp = wmean(p, 0, j1)
            mm = wmean(p, j1, j2)
            mq = wmean(p, j2, nb)
            if mm - mp < 0.25:
                continue
            if mq > mp + 0.5 * (mm - mp):
                continue
            tau1 = xs[j1]
            if not confirmed(tau1):
                continue
            sse = sse_const(p, 0, j1) + sse_const(p, j1, j2) + sse_const(p, j2, nb)
            cands.append((sse, j1, j2, mp, mm, mq))
    cands.sort(key=lambda c: c[0])
    for _, j1, j2, mp, mm, mq in cands:
        tau1 = xs[j1]
        mid_t = [ct[i] for i in range(len(ct)) if tau1 <= ct[i] < xs[j2]]
        mid = [cy[i] for i in range(len(ct)) if tau1 <= ct[i] < xs[j2]]
        # The mid window ends at the first long gap: readings after a
        # gap belong to the recovery, not the elevation.
        cut = len(mid_t)
        for i in range(1, len(mid_t)):
            if mid_t[i] - mid_t[i - 1] > 7.0:
                cut = i
                break
        mid_t = mid_t[:cut]
        mid = mid[:cut]
        rec_t = [ct[i] for i in range(len(ct)) if ct[i] > mid_t[-1]] if mid_t else []
        rec = [cy[i] for i in range(len(ct)) if ct[i] > mid_t[-1]] if mid_t else []
        pre = [cy[i] for i in range(len(ct)) if ct[i] < tau1]
        if len(mid) < 3 or len(rec) < 3 or len(pre) < 6:
            continue
        if mid_t[-1] - mid_t[0] < 1.0:
            continue
        if rec_t[-1] - rec_t[0] < 3.0:
            continue
        m_pre = med(pre)
        m_mid = med(mid)
        m_rec = med(rec)
        if m_mid - m_pre < 0.25:
            continue
        if m_rec > m_pre + 0.5 * (m_mid - m_pre):
            continue
        # Elevation must persist through the run, not just decay.
        half = len(mid) // 2
        first = med(mid[:half]) if half else m_mid
        second = med(mid[half:]) if half else m_mid
        if second < m_pre + 0.5 * (first - m_pre):
            continue
        thr = m_pre + 0.5 * (m_mid - m_pre)
        on = crossing(ct, cy, thr, tau1 - 10.0)
        if on is None:
            on = tau1
        return "spike_recovery", round(min(max(on, t[0]), t[-1]), 4)

    # --- Step: best constant -> constant split on binned medians,
    # among splits that could be a confirmed change (an end burst
    # alone must not win).
    best_m1 = None
    for j in range(1, nb):
        if not confirmed(xs[j]):
            continue
        s = sse_const(p, 0, j) + sse_const(p, j, nb)
        if best_m1 is None or s < best_m1[0]:
            best_m1 = (s, j)
    if best_m1 is None:
        best_m1 = (0.0, nb // 2)
    _, jm = best_m1
    tau_m = xs[jm]
    pre, post = raw_stats(tau_m)
    if pre and post:
        m0 = med(pre)
        post_span = ct[-1] - tau_m
        early = [cy[i] for i in range(len(ct))
                 if tau_m <= ct[i] < tau_m + 0.25 * post_span]
        late = [cy[i] for i in range(len(ct))
                if ct[i] >= tau_m + 0.6 * post_span]
        if early and late and confirmed(tau_m):
            m_early = med(early)
            m_late = med(late)
            d_late = m_late - m0
            if d_late >= 0.15:
                # A rise keeps climbing through the end; a step reaches
                # its plateau and stays there. Compare the late level
                # with the early and middle post levels: for a step the
                # middle already sits on the plateau.
                mid = [cy[i] for i in range(len(ct))
                       if tau_m + 0.35 * post_span <= ct[i]
                       < tau_m + 0.6 * post_span]
                m_mid = med(mid) if mid else m_early
                if (m_late - m_early >= max(0.15, 0.25 * d_late)
                        or m_late - m_mid >= max(0.12, 0.20 * d_late)):
                    label = "sustained_rise"
                    thr = m0 + max(0.08, 0.12 * d_late)
                    on = crossing(ct, cy, thr, tau_m - 20.0)
                    if on is None:
                        on = tau_m
                    # A validated kink (flat pre-segment) pins the onset
                    # better for slow linear rises.
                    best_k = None
                    for j in range(2, nb - 1):
                        s, b, c, tk = kink_fit(xs, ys, ws, j)
                        if best_k is None or s < best_k[0]:
                            best_k = (s, b, c, tk)
                    if best_k is not None:
                        _, b, c, tk = best_k
                        if c > 0 and b < 0.15 * (b + c) and tau_m - 15 <= tk <= (on or tau_m):
                            on = min(on, tk)
                else:
                    label = "step_stable"
                    thr = 0.5 * (m0 + m_late)
                    on = crossing(ct, cy, thr, tau_m - 20.0)
                    if on is None:
                        on = tau_m
                # Confirmation must hold from the estimated onset, not
                # from the split: a departure confined to the last few
                # readings is rule C, not a confirmed change.
                k = bisect.bisect_left(ct, on)
                if (len(ct) - k >= 7 and ct[-1] - ct[k] >= 14):
                    return label, round(min(max(on, t[0]), t[-1]), 4)

    # --- Rule C: a clear upward departure confined to the last readings.
    base_n = len(cy) - 6 if len(cy) > 12 else len(cy)
    m_base = med(cy[:base_n]) if base_n > 0 else med(cy)
    run = 0
    i = len(cy) - 1
    while i >= 0 and cy[i] > m_base + 0.25:
        run += 1
        i -= 1
    if run >= 2:
        run_vals = cy[len(cy) - run:]
        if med(run_vals) - m_base >= 0.3:
            t_first = ct[len(ct) - run]
            t_last = at[-1]
            t_pre = max([tt for tt in at if tt < t_first], default=t_first)
            measure = t_last - 0.5 * (t_pre + t_first)
            post_span = t_last - t_first
            transient = run_vals[-1] < run_vals[0] - 0.2
            earlier = [ys[i] for i in range(nb) if xs[i] < t_first]
            earlier_high = bool(earlier) and max(earlier) >= med(run_vals) - 0.1
            if not transient and not earlier_high and (measure < 7 or post_span < 14):
                return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as f:
                data = json.loads(f.readline())
            t = data["timestamps"]
            v = data["values"]
            label, onset = classify(t, v)
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
