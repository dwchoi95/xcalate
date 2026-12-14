"""Z3 checks for the real-arithmetic claims of the paper (Appendix B).

Run:  uv run --no-project --with z3-solver==5.4.1.0 python run.py proofs

Every check states what it expects. "unsat" means the negation of a
universal claim has no model, i.e. the claim holds for all symbolic reals.
"sat" means a counterexample exists; its model is printed. The script exits
non-zero if any check returns something other than what it expects.
See README.md for the statement each check corresponds to.
"""
from __future__ import annotations

import sys
from functools import reduce
from itertools import combinations

from z3 import (And, FPSort, FPVal, If, Implies, Int, IntVal,
                Not, Or, Q, Real, RNE, Solver, ToInt, fpGEQ, fpGT, fpLEQ,
                fpSub, sat, unsat)

BAD: list[str] = []


def check(name, constraints, expect, timeout_ms=60_000):
    s = Solver()
    s.set("timeout", timeout_ms)
    s.add(*constraints)
    r = s.check()
    ok = (expect == "unsat" and r == unsat) or (expect == "sat" and r == sat)
    print(f"{'PASS' if ok else 'FAIL'}  expect {expect:5}  got {str(r):7}  {name}")
    if r == sat:
        m = s.model()
        shown = sorted((d.name(), m[d]) for d in m.decls()
                       if not d.name().startswith(("H_", "dO")))
        print("      model:", ", ".join(f"{k}={v}" for k, v in shown))
    if not ok:
        BAD.append(name)
    return r


# ---------------------------------------------------------------- helpers
def vmax(xs):
    return reduce(lambda a, b: If(a >= b, a, b), xs)


def vmin2(a, b):
    return If(a <= b, a, b)


def absr(x):
    return If(x >= 0, x, -x)


def gap(xs):
    """Observed margin mu: top-1 minus top-2 (0 on a tie at the top).
    The second-largest entry of a multiset is max_{i<j} min(x_i, x_j)."""
    second = vmax([vmin2(xs[i], xs[j]) for i, j in combinations(range(len(xs)), 2)])
    return vmax(xs) - second


def first(conds):
    """Smallest index whose condition holds (len(conds) if none)."""
    e = IntVal(len(conds))
    for i in reversed(range(len(conds))):
        e = If(conds[i], IntVal(i), e)
    return e


def min_argmax(xs):
    m = vmax(xs)
    return first([x == m for x in xs])


def band_mask(xs, b):
    m = vmax(xs)
    return [x >= m - b for x in xs]


def bucket_mask(xs):
    """Top quantization bucket, width normalised to 1: floor(x) equal to the
    largest floor(x): the top bucket of the quantization variant of
    Lemma 2, after dividing scores by the width w."""
    ks = [ToInt(x) for x in xs]
    top = vmax(ks)
    return [k == top for k in ks]


def rule(xs, tau, mask, h=None):
    """Eq. 2 with candidate set `mask`; h = smallest id unless a general
    selector table h is given."""
    lower = first(mask) if h is None else h(mask)
    return If(gap(xs) > tau, min_argmax(xs), lower)


def general_selector(n, tag):
    """An arbitrary score-independent selector h: nonempty subset -> member.
    Returns (h, side constraints). Subsets are bitmasks over n tokens."""
    H = {S: Int(f"H_{tag}_{S}") for S in range(1, 2 ** n)}
    side = [Or([H[S] == i for i in range(n) if S >> i & 1]) for S in H]

    def h(mask):
        code = sum(If(c, 2 ** i, 0) for i, c in enumerate(mask))
        e = IntVal(-1)
        for S in H:
            e = If(code == S, H[S], e)
        return e

    return h, H, side


def pos(*xs):
    return [x > 0 for x in xs]


# ------------------------------------------------------------ Lemma 1
def lemma1():
    print("\n== Lemma 1 (greedy-margin stability)")
    za, zv, da, dv, eta = (Real(n) for n in ("za", "zv", "da", "dv", "eta"))
    m = Real("m")
    hyp = [absr(da) <= eta, absr(dv) <= eta, m <= za - zv]  # m = min over v
    zta, ztv = za + da, zv + dv
    check("L1.1 pair: z~a - z~v >= m - |da| - |dv|  (paper's inequality)",
          hyp + [Not(zta - ztv >= m - absr(da) - absr(dv))], "unsat")
    check("L1.2 pair: m > 2 eta  =>  z~a - z~v > 0",
          hyp + [m > 2 * eta, Not(zta - ztv > 0)], "unsat")
    for n in (3, 5):
        for a in range(n):
            z = [Real(f"z{i}") for i in range(n)]
            d = [Real(f"d{i}") for i in range(n)]
            eta = Real("eta")
            others = [z[v] for v in range(n) if v != a]
            zt = [z[i] + d[i] for i in range(n)]
            check(f"L1.3 |V|={n}, a={a}: m > 2 eta => a is the unique argmax of z~",
                  [absr(di) <= eta for di in d]
                  + [z[a] - vmax(others) > 2 * eta,
                     Not(And([zt[a] > zt[v] for v in range(n) if v != a]))],
                  "unsat")
    z0, z1, d0, d1, eta = (Real(n) for n in ("z0", "z1", "d0", "d1", "eta"))
    check("L1.4 boundary: m = 2 eta admits a tie in z~ (strict > is needed)",
          [absr(d0) <= eta, absr(d1) <= eta, eta > 0, z0 - z1 == 2 * eta,
           z0 + d0 == z1 + d1], "sat")


# ------------------------------------------------------------ Lemma 2
def construction(n, c, eps, eta, base, far, p=IntVal(0)):
    """Ideal logits: the ideal top is c above the runner-up p in {0, 1}
    (paper: p = 0, so z1 - z0 = c); every other token is below `far`.
    Env 1 widens the gap by eps, env 2 narrows it by eps (each of the two
    logits moves eps/2). Other tokens get arbitrary |d| <= eta."""
    z = [If(p == 0, base, base + c), If(p == 0, base + c, base)]
    z += [Real(f"zo{j}") for j in range(2, n)]
    side = [z[j] < far for j in range(2, n)]
    envs = []
    for e, sgn in ((1, 1), (2, -1)):
        d0 = If(p == 0, -sgn * eps / 2, sgn * eps / 2)
        d = [d0, -d0] + [Real(f"dO{e}_{j}") for j in range(2, n)]
        side += [absr(d[j]) <= eta for j in range(2, n)]
        envs.append([z[i] + d[i] for i in range(n)])
    return z, envs, side


def lemma2():
    print("\n== Lemma 2 (branch inconsistency), score band, h = smallest id")
    tau, b, eta, eps, base = (Real(n) for n in ("tau", "b", "eta", "eps", "base"))
    c = If(tau <= b, tau, b)  # min(tau, b)
    paper_eps = [eps > 0, eps <= eta, Implies(b < tau, eps < tau - b)]
    relaxed_eps = [eps > 0, eps / 2 <= eta]  # each logit moves eps/2 <= eta
    params = pos(tau, b, eta)

    def setup(n):
        z, (x1, x2), side = construction(n, c, eps, eta, base, base - b - 2 * eta)
        o1 = rule(x1, tau, band_mask(x1, b))
        o2 = rule(x2, tau, band_mask(x2, b))
        return z, x1, x2, side, o1, o2

    for n in (2, 3, 4, 5):
        _, _, _, side, o1, o2 = setup(n)
        check(f"L2.1 |V|={n}: paper's eps range => env1 commits 1, env2 commits 0",
              params + paper_eps + side + [Not(And(o1 == 1, o2 == 0))], "unsat")
    _, x1, x2, side, o1, o2 = setup(4)
    check("L2.2 any 0 < eps with eps/2 <= eta (no 'eps < tau - b') => fork",
          params + relaxed_eps + side + [Not(And(o1 == 1, o2 == 0))], "unsat")

    # Literal intermediate sentences of the paper, under the paper's eps range.
    mu1, mu2 = gap(x1), gap(x2)
    band2 = band_mask(x2, b)
    band1 = band_mask(x1, b)
    g = params + paper_eps + side
    check("L2.3 'observed gap ... min(tau,b) - eps' as mu fails when eps > min(tau,b)",
          g + [mu2 != c - eps], "sat")
    check("L2.3' ... holds when eps <= min(tau,b)",
          g + [eps <= c, mu2 != c - eps], "unsat")
    check("L2.4 b>=tau: 'second picks 0 from the band {0,1}' fails (eps > 2 tau: "
          "env2 keeps argmax 0)",
          g + [b >= tau, Not(And(mu2 <= tau, band2[0], band2[1],
                                 *[Not(band2[j]) for j in range(2, 4)]))], "sat")
    check("L2.4' ... holds when eps <= 2 tau",
          g + [b >= tau, eps <= 2 * tau,
               Not(And(mu2 <= tau, band2[0], band2[1],
                       *[Not(band2[j]) for j in range(2, 4)]))], "unsat")
    check("L2.5 b<tau: 'both take the lower branch' holds for the paper's eps",
          g + [b < tau, Not(And(mu1 <= tau, mu2 <= tau))], "unsat")
    check("L2.5' ... needs eps <= tau - b (fails without it)",
          params + relaxed_eps + side + [b < tau, Not(And(mu1 <= tau, mu2 <= tau))],
          "sat")
    check("L2.6 b<tau: 'bands {1} and {0,1}' fails (eps > 2b: band2 = {0})",
          g + [b < tau, Not(And(Not(band1[0]), band1[1], band2[0], band2[1]))], "sat")
    check("L2.6' ... holds when eps <= 2b",
          g + [b < tau, eps <= 2 * b,
               Not(And(Not(band1[0]), band1[1], band2[0], band2[1]))], "unsat")
    a1, a2 = min_argmax(x1), min_argmax(x2)
    check("L2.7 plain greedy argmax also forks for some paper-admissible eps "
          "(eps >= min(tau,b))", g + [eta <= 1, a1 != a2], "sat")
    check("L2.7' eps < min(tau,b) => plain greedy commits 1 in both: fork is "
          "caused by the rule", g + [eps < c, Not(And(a1 == 1, a2 == 1))], "unsat")

    def mn(x, y):
        return If(x <= y, x, y)

    star = If(b < tau, mn(eta, (tau - b) / 2), eta)
    check("L2.8 the witness eps* = min(eta, (tau-b)/2) if b<tau else eta is in "
          "the paper's range for all tau, b, eta > 0",
          params + [Not(And(star > 0, star <= eta,
                            Implies(b < tau, star < tau - b)))],
          "unsat")
    clean = [eps > 0, eps <= eta, eps < c, Implies(b < tau, eps <= tau - b)]
    lit = And(mu1 == c + eps, mu2 == c - eps, a1 == 1, a2 == 1, o1 == 1, o2 == 0,
              Not(band2[2]), Not(band2[3]),
              Implies(b >= tau, And(mu1 > tau, mu2 <= tau, band2[0], band2[1])),
              Implies(b < tau, And(mu1 <= tau, mu2 <= tau, Not(band1[0]), band1[1],
                                   band2[0], band2[1])))
    check("L2.9 suggested range 0 < eps <= eta, eps < min(tau,b), eps <= tau-b "
          "if b<tau: every sentence of the proof holds literally, greedy agrees",
          params + clean + side + [Not(lit)], "unsat")
    e2 = mn(mn(eta, c / 2), If(b < tau, (tau - b) / 2, eta))
    check("L2.10 that range is nonempty: eps = min(eta, min(tau,b)/2, (tau-b)/2 "
          "if b<tau)",
          params + [Not(And(e2 > 0, e2 <= eta, e2 < c,
                            Implies(b < tau, e2 <= tau - b)))], "unsat")

    # General selector h (any score-independent h(S) in S): label the tokens
    # so that h({0,1}) is the ideal runner-up.
    h, H, hside = general_selector(4, "band")
    _, (y1, y2), side = construction(4, c, eps, eta, base, base - b - 2 * eta, H[0b11])
    o1 = rule(y1, tau, band_mask(y1, b), h)
    o2 = rule(y2, tau, band_mask(y2, b), h)
    check("L2.11 every score-independent selector h (h(S) in S) forks: "
          "env1 commits the ideal top, env2 commits h({0,1})",
          params + relaxed_eps + side + hside
          + [Not(And(o1 == 1 - H[0b11], o2 == H[0b11]))], "unsat")

    # The "forks whenever opposite sides" sentence (Section 3.4, after Prop. 2).
    z = [Real(f"w{i}") for i in range(3)]
    d1 = [Real(f"u{i}") for i in range(3)]
    d2 = [Real(f"v{i}") for i in range(3)]
    x1 = [z[i] + d1[i] for i in range(3)]
    x2 = [z[i] + d2[i] for i in range(3)]
    check("L2.12 'Eq. 2 forks whenever two executions fall on opposite sides of "
          "the boundary' is false: opposite sides, same token",
          params + [tau <= 1, b <= 1, absr(z[2]) <= 10]
          + [absr(v) <= eta for v in d1 + d2]
          + [gap(x1) > tau, gap(x2) <= tau,
             rule(x1, tau, band_mask(x1, b)) == rule(x2, tau, band_mask(x2, b))],
          "sat")

    # A state whose top-2 gap lies within the perturbation magnitude of tau
    # with two candidates in the band need not fork. Generous reading:
    # |c - tau| <= 2 eta, any perturbation with |d| <= eta. If b < tau - 4 eta
    # no such state forks.
    cc = Real("cc")
    z = [base, base + cc, Real("zfar")]
    x1 = [z[i] + d1[i] for i in range(3)]
    x2 = [z[i] + d2[i] for i in range(3)]
    check("L2.13 a gap near tau need not fork when b < tau - 4 eta",
          params + [absr(v) <= eta for v in d1 + d2]
          + [absr(cc - tau) <= 2 * eta, b < tau - 4 * eta,
             z[2] < base - b - 2 * eta,
             rule(x1, tau, band_mask(x1, b)) != rule(x2, tau, band_mask(x2, b))],
          "unsat")


def numeric_example():
    print("\n== Lemma 2 numeric example: tau = b = 0.1, (9.88,10.02,1.0) vs (9.92,9.98,1.0)")
    tau = b = Q(1, 10)
    x1 = [Q(988, 100), Q(1002, 100), Q(1, 1)]
    x2 = [Q(992, 100), Q(998, 100), Q(1, 1)]
    o1 = rule(x1, tau, band_mask(x1, b))
    o2 = rule(x2, tau, band_mask(x2, b))
    bm = band_mask(x2, b)
    check("N.1 exact rationals: mu1 = 0.14 > tau, mu2 = 0.06 <= tau, band2 = {0,1}, "
          "tokens 1 and 0",
          [Not(And(gap(x1) == Q(14, 100), gap(x2) == Q(6, 100), bm[0], bm[1],
                   Not(bm[2]), o1 == 1, o2 == 0))], "unsat")
    check("N.2 it is an instance of the construction: z = (9.9, 10.0, 1.0), "
          "eps = 0.04 (each logit moves 0.02)",
          [Not(And(x1[0] == Q(99, 10) - Q(2, 100), x1[1] == 10 + Q(2, 100),
                   x2[0] == Q(99, 10) + Q(2, 100), x2[1] == 10 - Q(2, 100)))],
          "unsat")
    for name, sort in (("binary32", FPSort(8, 24)), ("binary64", FPSort(11, 53))):
        f = lambda v: FPVal(v, sort)  # noqa: E731  decimal literal rounded RNE
        t = f("0.1")
        y1 = [f("9.88"), f("10.02"), f("1.0")]
        y2 = [f("9.92"), f("9.98"), f("1.0")]
        mu1 = fpSub(RNE(), y1[1], y1[0])
        mu2 = fpSub(RNE(), y2[1], y2[0])
        thr = fpSub(RNE(), y2[1], t)
        ok = And(fpGT(mu1, t), fpLEQ(mu2, t), fpGEQ(y2[0], thr),
                 Not(fpGEQ(y2[2], thr)))
        check(f"N.3 IEEE {name} (RNE): same branches and bands", [Not(ok)], "unsat")


# ------------------------------------------------------- quantizer
def quantizer():
    print("\n== Quantization bucket (Eq. 2 with the band replaced by the top bucket)")
    tau, eta, eps = Real("tau"), Real("eta"), Real("eps")
    k = Int("k")
    n = 4
    relaxed_eps = [eps > 0, eps / 2 <= eta]
    params = pos(tau, eta)
    # width normalised to 1 (see README: the rule is scale invariant)
    c = If(tau <= 1, tau, 1) / 2  # c = min(tau, w)/2
    z, (x1, x2), side = construction(n, c, eps, eta, k, k - 2 * eta)
    o1 = rule(x1, tau, bucket_mask(x1))
    o2 = rule(x2, tau, bucket_mask(x2))
    check("Q.1 w=1, all tau, eta > 0, all 0 < eps <= 2 eta: z0 on a bucket edge k, "
          "z1 = k + min(tau,1)/2 => tokens 1 and 0",
          params + relaxed_eps + side + [Not(And(o1 == 1, o2 == 0))], "unsat")
    u1 = first(bucket_mask(x1))
    u2 = first(bucket_mask(x2))
    check("Q.2 ungated bucket rule (no gate, no tau): tokens 1 and 0",
          params + relaxed_eps + side + [Not(And(u1 == 1, u2 == 0))], "unsat")
    a1, a2 = min_argmax(x1), min_argmax(x2)
    check("Q.3 eps < c => plain greedy commits 1 in both (fork caused by the rule)",
          params + relaxed_eps + side + [eps < c, Not(And(a1 == 1, a2 == 1))], "unsat")
    # General selector: first show tokens 2.. never matter (|V| = 4), then
    # check every selector on the two remaining tokens. The labeling (which
    # of 0/1 is the ideal runner-up, sitting on the edge k) is split into its
    # two cases; a symbolic labeling makes Z3 return unknown.
    for p in (0, 1):
        _, xs, side = construction(n, c, eps, eta, k, k - 2 * eta, IntVal(p))
        check(f"Q.4 |V|=4, runner-up {p}: other tokens are never in the top "
              "bucket and do not change mu or the argmax",
              params + relaxed_eps + side
              + [Not(And([And(Not(bucket_mask(x)[2]), Not(bucket_mask(x)[3]),
                              gap(x) == gap(x[:2]),
                              min_argmax(x) == min_argmax(x[:2]))
                          for x in xs]))], "unsat")
        h, H, hside = general_selector(2, "bucket")
        _, (y1, y2), side = construction(2, c, eps, eta, k, k - 2 * eta, IntVal(p))
        o1 = rule(y1, tau, bucket_mask(y1), h)
        o2 = rule(y2, tau, bucket_mask(y2), h)
        check(f"Q.5 runner-up {p} = h({{0,1}}): every score-independent selector "
              "h on the top bucket forks",
              params + relaxed_eps + side + hside
              + [H[0b11] == p, Not(And(o1 == 1 - p, o2 == p))], "unsat")


# ------------------------------------------------------- Proposition 1
def prop1():
    print("\n== Proposition 1 (state-local agreement) and Eq. 3")
    ta, tv, ra, rv = (Real(n) for n in ("gpu_a", "gpu_v", "ref_a", "ref_v"))
    Da, Dv = ta - ra, tv - rv
    check("P1.1 pair: ref_a - ref_v >= (gpu_a - gpu_v) - |Da| - |Dv|",
          [Not(ra - rv >= (ta - tv) - absr(Da) - absr(Dv))], "unsat")
    check("P1.2 pair: gpu_a - gpu_v > |Da| + |Dv|  =>  ref_a > ref_v",
          [ta - tv > absr(Da) + absr(Dv), Not(ra > rv)], "unsat")
    n = 4
    g = [Real(f"g{i}") for i in range(n)]
    r = [Real(f"r{i}") for i in range(n)]
    D = [g[i] - r[i] for i in range(n)]
    M = vmax([absr(x) for x in D])
    mu = gap(g)

    def local(a, strict=True):
        return And([(g[a] - g[v] > absr(D[a]) + absr(D[v])) if strict
                    else (g[a] - g[v] >= absr(D[a]) + absr(D[v]))
                    for v in range(n) if v != a])

    def top1(a):
        return And([g[a] >= g[u] for u in range(n)])

    for a in range(n):
        check(f"P1.3 |V|=4, a={a}: local condition => a = unique argmax of ref "
              "= min argmax (Eq. 3 lower branch)",
              [local(a), Not(And(And([r[a] > r[v] for v in range(n) if v != a]),
                                 min_argmax(r) == a))], "unsat")
    check("P1.4 boundary: with >= instead of >, ref may tie and min argmax != a",
          [local(1, strict=False), And([g[1] > g[v] for v in (0, 2, 3)]),
           min_argmax(r) != 1], "sat")
    for a in range(n):
        check(f"P1.5 a={a} GPU top-1: gpu_a - gpu_v >= mu for every v",
              [top1(a), Not(And([g[a] - g[v] >= mu for v in range(n) if v != a]))],
              "unsat")
        check(f"P1.6 a={a} GPU top-1: mu > 2 max_v|D_v| => local condition",
              [top1(a), mu > 2 * M, Not(local(a))], "unsat")
    Mx = vmax([absr(D[v]) for v in range(n) if v != 0])
    check("P1.7 the max must include a itself: mu > 2 max_{v!=a}|D_v| does not suffice",
          [top1(0), mu > 2 * Mx, min_argmax(r) != 0], "sat")
    check("P1.8 boundary: mu = 2 max|D| admits min argmax(ref) != a",
          [top1(1), mu > 0, mu >= 2 * M, min_argmax(r) != 1], "sat")
    check("P1.9 local is strictly weaker than global (local holds, global fails)",
          [top1(0), local(0), Not(mu > 2 * M)], "sat")

    # One step of Eq. 3 in two environments: GPU logits g1, g2, host
    # references r1, r2 with the same min argmax (argmax stability only).
    tau = Real("tau")
    g1 = [Real(f"g1_{i}") for i in range(n)]
    g2 = [Real(f"g2_{i}") for i in range(n)]
    r1 = [Real(f"r1_{i}") for i in range(n)]
    r2 = [Real(f"r2_{i}") for i in range(n)]

    def xcalate(gg, rr):
        return If(gap(gg) > tau, min_argmax(gg), min_argmax(rr))

    def cond(gg, rr):
        a = min_argmax(gg)
        return And([Implies(And(a == i, v != i),
                            gg[i] - gg[v] > absr(gg[i] - rr[i]) + absr(gg[v] - rr[v]))
                    for i in range(n) for v in range(n)])

    base = [tau > 0, min_argmax(r1) == min_argmax(r2)]
    small = [And(v >= -4, v <= 4) for v in g1 + g2 + r1 + r2]  # readable model
    check("P1.10 Eq. 3 step: (keep => Prop. 1 condition) in both envs and equal "
          "reference argmax => same token",
          base + [Implies(gap(g1) > tau, cond(g1, r1)),
                  Implies(gap(g2) > tau, cond(g2, r2)),
                  xcalate(g1, r1) != xcalate(g2, r2)], "unsat")
    check("P1.11 Eq. 3 step forks if Prop. 1's condition fails at a kept decision",
          base + small + [xcalate(g1, r1) != xcalate(g2, r2)], "sat")


if __name__ == "__main__":
    lemma1()
    lemma2()
    numeric_example()
    quantizer()
    prop1()
    print(f"\n{'ALL CHECKS AS EXPECTED' if not BAD else 'UNEXPECTED: ' + '; '.join(BAD)}")
    sys.exit(1 if BAD else 0)
