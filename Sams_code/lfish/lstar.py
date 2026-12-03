"""
lstar.py - Angluin's L* algorithm, written from scratch.

WHY L*.  We want the SMALLEST deterministic automaton that reproduces the behaviour.  L*
(Angluin 1987) is the classic algorithm that finds the minimal DFA of a language by asking
a teacher questions, and it is guaranteed to return exactly the minimal one (Myhill-Nerode:
two histories are the same state iff no future can tell them apart).  Here the "language"
is "sequences of keystrokes that can occur", and the teacher (teachers.py) answers from the
noise-cleaned recordings.

THE IDEA IN ONE PARAGRAPH.  Keep a table.  Rows are histories we have seen (S).  Columns
are experiments (E): "append this future and ask the teacher if the result is possible".
A row's content = its answers to every experiment.  Two histories with the same row behave
alike so far -> same state.  If a one-step extension of a history has a row that no
history has -> a missing state (table not CLOSED, add that history).  If two histories with
the same row split after some symbol -> a missing experiment (table not CONSISTENT, add
the experiment).  When both hold, read the automaton off the table and ask the teacher
whether it is right (equivalence query).  If not, the teacher gives a counterexample and
we learn from it.  Each loop adds at least one state, so it terminates.

The learner talks to a *teacher* with two methods:
    membership(word) -> bool            is `word` in the language?
    equivalence(dfa) -> word | None     None if `dfa` is right, else a counterexample

State of the learner (the "observation table"):
    S  - access strings (rows).  Prefix-closed.  Each distinct row becomes a DFA state.
    E  - experiments (columns).  Suffix-closed.  E[0] is the empty word.
    row(s) = ( s+e in L ?  for e in E )

The table is *closed* if every one-step extension s.a of a row in S has a row equal to some
row of S, and *consistent* if two strings of S with equal rows keep equal rows after any
symbol.  When both hold a hypothesis DFA is read off the table and put to the teacher.

Counterexample handling (ce_mode):
    "angluin"  add every prefix of the counterexample to S        (Angluin 1987)
    "mp"       add every suffix of the counterexample to E        (Maler & Pnueli 1995)
    "rs"       binary-search the one suffix that matters, add it  (Rivest & Schapire 1993)
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .automata import DFA, Symbol, Word

CE_MODES = ("angluin", "mp", "rs")


# Angluin's L*.  Keeps an observation table: rows S (prefixes) and S.A (their one-letter
# extensions), columns E (distinguishing suffixes), cell = teacher.membership(s+e).
# Loop: make the table closed and consistent -> build a hypothesis DFA -> ask the teacher an
# equivalence query -> add the counterexample -> repeat.  The final DFA is the MINIMAL one (Myhill-Nerode).
class LStar:
    def __init__(self, alphabet: Sequence[Symbol], teacher, ce_mode: str = "rs",
                 max_rounds: int = 10_000, max_states: Optional[int] = None,
                 log: Optional[Callable[[str], None]] = None):
        if ce_mode not in CE_MODES:
            raise ValueError(f"ce_mode must be one of {CE_MODES}")
        self.alphabet = tuple(alphabet)
        self.teacher = teacher
        self.ce_mode = ce_mode
        self.max_rounds = max_rounds
        self.max_states = max_states
        self.log = log or (lambda msg: None)
        self.S: List[Word] = [()]
        self.E: List[Word] = [()]
        self._in_S = {()}
        self._in_E = {()}
        self._cache: Dict[Word, bool] = {}
        self.n_membership = 0       # distinct membership queries sent to the teacher
        self.n_equivalence = 0
        self.rounds: List[dict] = []
        self._access: Dict[int, Word] = {}

    # ------------------------------------------------------------------ queries
    def mq(self, word: Word) -> bool:
        """Membership query, cached: the teacher is asked about each word at most once."""
        v = self._cache.get(word)
        if v is None:
            v = bool(self.teacher.membership(word))
            self._cache[word] = v
            self.n_membership += 1
        return v

    def row(self, s: Word) -> Tuple[bool, ...]:
        """The table row of history s: the teacher's answer for s+e for every experiment e."""
        return tuple(self.mq(s + e) for e in self.E)

    # ------------------------------------------------------------------ table edits
    def _add_row(self, s: Word) -> bool:
        if s in self._in_S:
            return False
        self.S.append(s)
        self._in_S.add(s)
        return True

    # Add a distinguishing suffix (column); returns False if it was already there.
    def _add_col(self, e: Word) -> bool:
        if e in self._in_E:
            return False
        self.E.append(e)
        self._in_E.add(e)
        return True

    def lower(self) -> List[Word]:
        """One-step extensions s.a of rows in S that are not themselves in S."""
        out, seen = [], set()
        for s in self.S:
            for a in self.alphabet:
                t = s + (a,)
                if t not in self._in_S and t not in seen:
                    seen.add(t)
                    out.append(t)
        return out

    def _close_and_make_consistent(self) -> None:
        """Repair the table until it is closed AND consistent (the precondition for a hypothesis).
        All missing rows are added in one batch per pass, which is faster than one at a time."""
        while True:
            # --- closedness: every lower row must equal some upper row ---------------
            upper = {self.row(s) for s in self.S}
            fresh: Dict[Tuple[bool, ...], Word] = {}
            for t in self.lower():
                r = self.row(t)
                if r not in upper and r not in fresh:
                    fresh[r] = t                      # one representative per new row
            if fresh:
                for t in fresh.values():
                    self._add_row(t)
                self.log(f"  not closed: +{len(fresh)} state(s)")
                if self.max_states and len(self.S) > self.max_states:
                    raise RuntimeError(f"state cap {self.max_states} exceeded")
                continue
            # --- consistency: equal rows must stay equal after every symbol ---------
            groups: Dict[Tuple[bool, ...], List[Word]] = defaultdict(list)
            for s in self.S:
                groups[self.row(s)].append(s)
            new_cols = []
            for g in groups.values():
                s0 = g[0]
                for s1 in g[1:]:
                    for a in self.alphabet:
                        r0, r1 = self.row(s0 + (a,)), self.row(s1 + (a,))
                        if r0 != r1:
                            j = next(i for i, (x, y) in enumerate(zip(r0, r1)) if x != y)
                            new_cols.append((a,) + self.E[j])
            added = sum(self._add_col(c) for c in new_cols)
            if added:
                self.log(f"  not consistent: +{added} column(s)")
                continue
            return

    # ------------------------------------------------------------------ hypothesis
    def hypothesis(self) -> DFA:
        """Read the automaton off a closed, consistent table.
        state = distinct row;  transition(row(s), a) = row(s+a);  accepting iff the row's
        epsilon column (E[0]) is true;  start = row of the empty history."""
        rep: Dict[Tuple[bool, ...], Word] = {}
        for s in self.S:
            rep.setdefault(self.row(s), s)
        ids = {r: i for i, r in enumerate(rep)}
        delta = {}
        for r, s in rep.items():
            for a in self.alphabet:
                delta[(ids[r], a)] = ids[self.row(s + (a,))]
        accepting = [ids[r] for r, s in rep.items() if self.mq(s)]       # column E[0] = epsilon
        self._access = {ids[r]: s for r, s in rep.items()}
        return DFA(self.alphabet, ids[self.row(())], delta, accepting, len(ids))

    # ------------------------------------------------------------------ counterexamples
    def _process_counterexample(self, hyp: DFA, ce: Word) -> None:
        """Learn from a word on which the hypothesis and the teacher disagree.
        Three published strategies; all force at least one new state next round."""
        if self.ce_mode == "angluin":
            for i in range(len(ce) + 1):
                self._add_row(ce[:i])
        elif self.ce_mode == "mp":
            for i in range(len(ce), -1, -1):
                self._add_col(ce[i:])
        else:  # "rs": find i with  alpha(i) != alpha(i+1)  by binary search
            # alpha(i) = teacher's answer for  access(state reached after ce[:i]) + ce[i:].
            # alpha(0) is the true answer and alpha(len) is the hypothesis's answer, and they
            # differ, so somewhere alpha flips: the suffix ce[i+1:] there is the one experiment
            # the table is missing.  Binary search finds it with O(log n) membership queries.
            def alpha(i: int) -> bool:
                q = hyp.run(ce[:i])
                return self.mq(self._access[q] + ce[i:])
            lo, hi = 0, len(ce)            # alpha(lo) != alpha(hi) is invariant
            if alpha(lo) == alpha(hi):     # cannot happen for a true counterexample
                for i in range(len(ce), -1, -1):
                    self._add_col(ce[i:])
                return
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if alpha(mid) != alpha(lo):
                    hi = mid
                else:
                    lo = mid
            self._add_col(ce[hi:])

    # ------------------------------------------------------------------ main loop
    def run(self) -> DFA:
        """The L* loop:  repair table -> hypothesis -> equivalence query -> learn from the
        counterexample -> repeat until the teacher accepts the hypothesis."""
        for rnd in range(1, self.max_rounds + 1):
            self._close_and_make_consistent()
            hyp = self.hypothesis()
            self.n_equivalence += 1
            ce = self.teacher.equivalence(hyp)
            self.rounds.append({"round": rnd, "states": len(hyp.live_states()),
                                "rows": len(self.S), "cols": len(self.E),
                                "membership": self.n_membership, "counterexample": ce})
            self.log(f"round {rnd}: {len(hyp.live_states())} live states, |S|={len(self.S)}, "
                     f"|E|={len(self.E)}, MQ={self.n_membership}, "
                     f"{'DONE' if ce is None else 'counterexample len %d' % len(ce)}")
            if ce is None:
                return hyp
            ce = tuple(ce)
            # sanity check on the teacher: a real counterexample is classified WRONG by hyp
            if hyp.accepts(ce) == self.mq(ce):
                raise RuntimeError("teacher returned a word the hypothesis already classifies correctly")
            self._process_counterexample(hyp, ce)
        raise RuntimeError("max_rounds reached")

    # ------------------------------------------------------------------ display
    def table_str(self, label=lambda w: "".join(map(str, w)) or "ε") -> str:
        cols = [label(e) for e in self.E]
        w0 = max([3] + [len(label(s)) for s in self.S + self.lower()])
        head = " " * w0 + " | " + " ".join(cols)
        lines = [head, "-" * len(head)]
        for s in self.S:
            lines.append(f"{label(s):<{w0}} | " + " ".join(f"{int(v):>{len(c)}}" for v, c in zip(self.row(s), cols)))
        lines.append("-" * len(head))
        for t in self.lower():
            lines.append(f"{label(t):<{w0}} | " + " ".join(f"{int(v):>{len(c)}}" for v, c in zip(self.row(t), cols)))
        return "\n".join(lines)
