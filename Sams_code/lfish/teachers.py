"""
teachers.py - answering L*'s questions from recorded data.

L* needs a teacher that can answer  "is this behaviour sequence possible?"  for ANY sequence,
including ones nobody ever recorded.  A pile of recordings cannot do that by itself, so we
define a precise, generalising notion of "possible" from the data:

    The (k, p, window) language of a corpus:
        w is possible  iff  every block of `window` consecutive behaviours in w is an
        *allowed window*: it occurs in at least k different recordings AND makes up at
        least a fraction p of the occurrences of its (window-1)-behaviour context.
        (A string shorter than the window is possible iff it fits inside an allowed window.)

  * k filters one-off slips; p filters transitions that are rare relative to their context,
    which is what coding noise looks like when it is spread over all behaviours.  On this
    data (30-50% disagreement between two codings of the same session) p matters far more
    than k: with tens of thousands of events almost every pair of behaviours occurs
    dozens of times, so an absolute count removes nothing.
  * the window is how much recent history the animal is allowed to "remember"; strings longer
    than the window are possible if every window-sized piece is.  So the language is infinite
    and generalises beyond what was recorded.
  * the language is closed under taking substrings, so "every state is initial": a recording
    may begin anywhere.

Equivalence queries cannot be exact (no oracle), so they are answered by testing the
hypothesis on (a) every supported block and (b) random walks through the language, with a
few random wrong-way steps to probe the boundary.  This is Angluin's sampling-based
equivalence test; a pass is statistical evidence, not proof.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Dict, Optional, Sequence, Tuple

from .automata import DFA, Word
from .traces import Trace


# Lower end of the Wilson 95% confidence interval for a proportion c/n; more reliable than c/n
# when n is small.  Used by the optional 'wilson' noise rule.
def _wilson_lower(c: int, n: int, z: float = 1.96) -> float:
    p = c / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5) / d


def _binom_sf(c: int, n: int, q: float) -> float:
    """P(X >= c) for X ~ Binomial(n, q)."""
    from scipy.stats import binom
    return float(binom.sf(c - 1, n, q))


class WindowTeacher:
    """See module docstring.  Parameters:

    window       how many recent behaviours matter (context length = window-1)
    min_support  a window must occur in >= this many different recordings   (evidence)
    rare_enrich  protects rare behaviours from min_prob: the bar for a window ending in
                 behaviour b is min(min_prob, rare_enrich * base_rate(b)); 0 disables
    cover        COMMON-arrow rule (1.0 = off): keep an arrow if it is among the commonest exits of its source until they
                 account for this share of its departures, or among the commonest entries of its target until they account
                 for this share of its arrivals
    either_node  a window is also real if it carries >= min_prob of the departures from its SOURCE node (not only of the arrivals at its target), so the main exits of a rare behaviour are kept
    rescue_min_share  the rescue does not apply to an arrow under this share of BOTH arrivals at its target and departures from its source (default off; 1% in use)
    rescue_recordings  RESCUE: a window seen in >= this many different recordings is kept even
                 if its share is below min_prob (many independent recordings = real habit, not an
                 observer slip); 0 disables
    min_prob     a window must make up >= this fraction of what follows its context
                 (relative threshold: filters transitions that are rare *relative to their
                 context*, which is how coding noise looks; 0 disables)
    """

    def __init__(self, traces: Sequence[Trace], alphabet: Sequence[str], window: int = 3,
                 min_support: int = 2, min_prob: float = 0.0, rare_enrich: float = 0.0, method: str = "ratio", share: str = "from", min_lift: float = 0.0, rescue_recordings: int = 0, rescue_min_share: float = 0.0, either_node: bool = False, cover: float = 1.0,
                 eps: float = 0.3, alpha: float = 0.01, n_walks: int = 600,
                 walk_len: Optional[int] = None, seed: int = 0):
        if window < 1:
            raise ValueError("window >= 1")
        self.alphabet = tuple(alphabet)
        self.window = window
        self.k = min_support
        self.min_prob = min_prob
        self.rare_enrich = rare_enrich
        self.method, self.eps, self.alpha, self.share = method, eps, alpha, share
        self.min_lift = min_lift
        self.n_walks = n_walks
        self.walk_len = walk_len or 4 * window + 4
        self.seed = seed
        self.n_membership = 0
        self.n_equivalence = 0
        occ: Counter = Counter()          # occurrences of every n-gram, n <= window
        sup: Counter = Counter()          # number of distinct recordings containing it
        total = 0
        by_group = defaultdict(set)       # evidence is counted per INDEPENDENT recording (trial / animal), not per trace:
        for t in traces:                  # a trial has a left-male and a right-male trace that share one female
            s = t.symbols
            total += len(s)
            for n in range(1, window + 1):
                for i in range(len(s) - n + 1):
                    g = s[i:i + n]
                    occ[g] += 1
                    by_group[t.group].add(g)
        for seen in by_group.values():
            sup.update(seen)
        # ---- NOISE CLEANING: decide which windows (n-grams) count as real behaviour ----------
        # Three filters, all relative to how often things happen so rare-but-real behaviours
        # survive while random coding slips do not:
        #   1. min_support: the window must occur in >= k DIFFERENT recordings (one observer
        #      slip or one odd session cannot create a rule);
        #   2. min_prob: the window must be >= p of what follows its context (a transition
        #      that is a tiny share of its context is what spread-out noise looks like);
        #   3. rare_enrich: for a RARE behaviour the bar of (2) is replaced by "twice its base
        #      rate" so it is kept when it clusters after particular behaviours (a habit) but
        #      dropped when it appears anywhere at chance level (noise).
        allowed = set()
        for g, c in occ.items():
            if len(g) != window or sup[g] < min_support:
                continue
            # share = the fraction the window represents of its DENOMINATOR:
            #   "from": of everything that follows the context g[:-1]   (row-normalised, P(next | last))
            #   "to"  : of everything that ARRIVES at the target g[1:]   (column-normalised, P(last | next)):
            #           "how much of the traffic into this state comes through this arrow, no matter where
            #           it comes from".  A rare behaviour reached mostly one way scores high; a common
            #           behaviour reached a stray way scores low.
            if share == "to" and window > 1:
                ctx = occ[g[1:]]
            else:
                ctx = occ[g[:-1]] if window > 1 else total
            thr = min_prob
            if rare_enrich and total:
                # a rare behaviour is judged against ITS OWN base rate, not the common-behaviour
                # bar: keep the window if it follows this context rare_enrich x more often than
                # chance (noise lands anywhere at about the base rate; real habits do not)
                thr = min(min_prob, rare_enrich * occ[g[-1:]] / total)
            if method == "wilson":
                # lower 95% Wilson bound of the transition probability must clear min_prob:
                # a count of 3 out of 4 is NOT as convincing as 300 out of 400
                ok = ctx > 0 and _wilson_lower(c, ctx) >= min_prob
            elif method == "binom":
                # significance against a NOISE NULL: observer noise drops behaviour b after any
                # context at about eps * base_rate(b); keep the window only if it is seen
                # significantly more often than that (one-sided binomial test, Bonferroni).
                q0 = min(1.0, eps * occ[g[-1:]] / total) if total else 1.0
                n_tests = max(1, len(occ))
                # PLUS a floor: a transition that is under min_prob of its context is treated as
                # animal/observer error however significant the test says it is.
                ok = ctx > 0 and c / ctx >= min_prob and _binom_sf(c, ctx, q0) < alpha / n_tests
            else:
                ok = bool(ctx) and c / ctx >= thr
                if not ok and either_node and window > 1 and occ[g[:-1]]:
                    ok = c / occ[g[:-1]] >= min_prob      # judged against its source node instead
            if ok and min_lift and total and window > 1:
                # ASSOCIATION test: noise drops events after sources in proportion to how common
                # each source is, so a noise arrow carries about the SOURCE's overall share of the
                # traffic into b.  Require the arrow to carry min_lift x more than that.
                #   lift = (c / arrivals(b)) / (occurrences(source) / all events)
                arrivals_b = occ[g[1:]]
                ok = arrivals_b > 0 and (c / arrivals_b) / (occ[g[:-1]] / total) >= min_lift
            if not ok and rescue_recordings and sup[g] >= rescue_recordings and not (ctx > 0 and c / ctx < rescue_min_share and c / max(1, occ[g[:-1]]) < rescue_min_share):
                ok = True      # RESCUE: recurs across many independent recordings, so it is not noise.
                #               FLOOR: unless it carries under rescue_min_share (1%) of arrivals at its target AND
                #               under 1% of departures from its source: rare from both sides looks like a slip.
                #               (An arrow out of a rare behaviour has a large departure share and is kept.)
            if ok:
                allowed.add(g)
        if cover < 1.0 and window > 1:
            # COMMON arrows, judged against the arrow's own two behaviours (never the total number of
            # transitions): an arrow is kept if it is one of the commonest EXITS of its source, until
            # they cover `cover` of the source's departures, OR one of the commonest ENTRIES of its
            # target, until they cover `cover` of the target's arrivals.  The second test matters for
            # a rare behaviour: its one way in is a tiny share of the source's exits but all of its arrivals.
            def top(groupkey):
                by = defaultdict(list)
                for g in allowed:
                    by[groupkey(g)].append((occ[g], g))
                kept = set()
                for lst in by.values():
                    lst.sort(key=lambda x: (-x[0], x[1]))
                    tot_ = sum(n for n, _ in lst); cum = 0
                    for n, g in lst:
                        if cum / tot_ >= cover:
                            break
                        kept.add(g); cum += n
                return kept
            allowed = top(lambda g: g[:-1]) | top(lambda g: g[1:])
        self.allowed = allowed
        # shorter strings are possible iff they can sit inside an allowed window
        factors = set()
        for g in allowed:
            for a in range(len(g)):
                for b in range(a + 1, len(g) + 1):
                    factors.add(g[a:b])
        self.factors = factors
        self.supported = sorted(allowed)

    # ------------------------------------------------------------------ MQ
    def possible(self, w: Word) -> bool:
        if not w:
            return True
        n = self.window
        if len(w) < n:
            return w in self.factors
        A = self.allowed
        return all(w[i:i + n] in A for i in range(len(w) - n + 1))

    # L* membership query: is w a possible behaviour sequence?  (counted for reporting)
    def membership(self, w: Word) -> bool:
        self.n_membership += 1
        return self.possible(w)

    # ------------------------------------------------------------------ EQ
    def _first_disagreement(self, hyp: DFA, w: Word) -> Optional[Word]:
        """Shortest prefix of w on which hyp and the teacher disagree (None if none)."""
        q = hyp.start
        if (q in hyp.accepting) != self.possible(()):
            return ()
        for i, a in enumerate(w):
            q = hyp.delta.get((q, a))
            p = w[:i + 1]
            if (q is not None and q in hyp.accepting) != self.possible(p):
                return p
            if q is None and not self.possible(p):
                return None            # both reject from here on (language is prefix-closed)
        return None

    def equivalence(self, hyp: DFA) -> Optional[Word]:
        """Equivalence query.  With a corpus there is no oracle, so (as Angluin proposed) test
        the hypothesis on samples: (a) every allowed window, (b) random walks through the
        allowed language with ~15% wrong-way steps.  Returns the shortest disagreeing prefix.
        Passing is statistical evidence, not proof."""
        self.n_equivalence += 1
        # (a) systematic: hypothesis must accept every supported block
        for g in self.supported:
            ce = self._first_disagreement(hyp, g)
            if ce is not None:
                return ce
        # (c) systematic: test EVERY arrow of the hypothesis.  For each hypothesis state take its shortest access word u
        # and try u followed by every one- and two-symbol continuation.  This catches an arrow the hypothesis wrongly
        # allows out of a RARELY visited state, which random walks can miss (found on the repeat-free male data,
        # where the walks never tried place material -> zig zag, chase or creep).
        access = {hyp.start: ()}
        queue = [hyp.start]
        for q in queue:
            for a in hyp.alphabet:
                r = hyp.delta.get((q, a))
                if r is not None and r not in access:
                    access[r] = access[q] + (a,)
                    queue.append(r)
        for u in sorted(access.values(), key=lambda x: (len(x), x)):
            for a in self.alphabet:
                for v in [(a,)] + [(a, b) for b in self.alphabet]:
                    ce = self._first_disagreement(hyp, u + v)
                    if ce is not None:
                        return ce
        # (b) random walks along the language, with occasional off-language probes
        rng = random.Random(self.seed * 1_000_003 + self.n_equivalence)
        for _ in range(self.n_walks):
            w: Word = ()
            for _ in range(self.walk_len):
                allowed = [a for a in self.alphabet if self.possible(w + (a,))]
                if not allowed or rng.random() < 0.15:
                    a = rng.choice(self.alphabet)          # probe the boundary
                else:
                    a = rng.choice(allowed)
                w = w + (a,)
                ce = self._first_disagreement(hyp, w)
                if ce is not None:
                    return ce
                if not self.possible(w):
                    break
        return None


def window_dfa(teacher: WindowTeacher) -> DFA:
    """The (k, window) language built DIRECTLY, with no queries: a state is the last
    (window-1) behaviours.  It is the same language L* learns from WindowTeacher, so
    minimising it must give exactly L*'s answer (checked in tests).  L* is not needed to
    get this automaton from a fixed corpus; it matters when the teacher is something you
    can only ask (a person, a simulator, a trained model)."""
    n = teacher.window
    ids: Dict[Word, int] = {(): 0}
    todo = [()]
    delta = {}
    while todo:
        ctx = todo.pop()
        for a in teacher.alphabet:
            if not teacher.possible(ctx + (a,)):
                continue
            nxt = (ctx + (a,))[-(n - 1):] if n > 1 else ()
            if nxt not in ids:
                ids[nxt] = len(ids)
                todo.append(nxt)
            delta[(ids[ctx], a)] = ids[nxt]
    return DFA(teacher.alphabet, 0, delta, None, len(ids))
