"""Consumer regression for the re-pin to traminex revision 5ecc8d89 (2026-11-23).

The reviewed manifest update (``DUPLICATES.md``, "2026-11-23 reviewed manifest update to traminex
5ecc8d89") compared 56 public calls of this package that reach traminex under the former pin
``2cbb3472`` and the new revision, then ran this package's full suite. Two changes of the delta reach
this package's results:

- ``traminex.disstree`` labels the levels of a date predictor with their dates, as R does (traminex
  commit ``acdb3186``); under ``2cbb3472`` the labels were the dates' nanosecond counts
  (``"1.578096e+18"``);
- traminex refuses duplicate sequence IDs, as R refuses duplicate ``row.names`` (``7bf5489b``), so
  ``fuzzyseqplot``'s expansion now names repeated rows as R's row selection does.

The other differences are last-bit changes of permutation sums and a private ``_rule_bounds`` entry in
a split's ``info`` mapping; they change no reported statistic.

R references: R 4.6.2, WeightedCluster 2.0, TraMineR 2.2-14 under ``LC_ALL=C.UTF-8``, run on
2026-11-23 (the calls are quoted beside each test).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from weightedcluster import wcPropertyClustering

_POINTS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 5.0, 5.1, 5.2, 5.3, 5.4, 5.5])
_DAYS = [3, 40, 77, 101, 150, 190, 400, 420, 460, 500, 530, 600]

R_LABELS = [
    "2020-01-04",
    "2020-02-10",
    "2020-03-18",
    "2020-04-11",
    "2020-05-30",
    "2020-07-09",
    "2021-02-04",
    "2021-02-24",
    "2021-04-05",
    "2021-05-15",
    "2021-06-14",
    "2021-08-23",
]
R_INDEX = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]
R_FITTED = [2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3]


def test_fuzzyseqplot_names_repeated_rows_as_r_does():
    # traminex 5ecc8d89 refuses duplicate sequence IDs, as R refuses duplicate
    # row.names; fuzzyseqplot's expansion repeats every sequence once per cluster.
    # R: seqdef(X, id = c("p1", "p2", "p3", "p4"))[rep(1:4, 2), ] has the row names
    # p1 p2 p3 p4 p1.1 p2.1 p3.1 p4.1 (live R, 2026-11-23).
    from traminex import seqdef

    from weightedcluster.fuzzy import _prepare_fuzzyseqplot_data

    X = np.array([["A", "A"], ["A", "B"], ["B", "A"], ["B", "B"]])
    sequences = seqdef(X, id=["p1", "p2", "p3", "p4"], weights=[1.0, 2.0, 3.0, 4.0])
    membership = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8]])

    prepared = _prepare_fuzzyseqplot_data(sequences, membership)

    assert list(prepared["seqdata"].ids) == ["p1", "p2", "p3", "p4", "p1.1", "p2.1", "p3.1", "p4.1"]
    assert list(prepared["source_ids"]) == ["p1", "p2", "p3", "p4"] * 2


def test_property_tree_labels_date_levels_with_their_dates_as_r_does():
    # R: wcPropertyClustering(as.dist(D), data.frame(d = d), R = 1, max.depth = 2).
    diss = np.abs(_POINTS[:, None] - _POINTS[None, :])
    dates = pd.Timestamp("2020-01-01") + pd.to_timedelta(_DAYS, unit="D")

    tree = wcPropertyClustering(diss, pd.DataFrame({"d": pd.Series(dates)}), R=1, max_depth=2)

    split = tree["root"]["split"]
    assert [str(label) for label in split["labels"]] == R_LABELS
    assert [int(side) for side in split["index"]] == R_INDEX
    assert [int(node) for node in tree["fitted"]] == R_FITTED
