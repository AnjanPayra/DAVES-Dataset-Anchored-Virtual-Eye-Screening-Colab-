"""24-2 test-point layout (right-eye orientation, 54 points incl. 2 blind-spot points) and a spread-out test order."""
import numpy as np

ROW_COLS = [range(3, 7), range(2, 8), range(1, 9), range(0, 9), range(0, 9), range(1, 9), range(2, 8), range(3, 7)]  # mirrored: nasal extra column at 0, blind spot at column 7
POS = np.array([(r, c) for r, cols in enumerate(ROW_COLS) for c in cols])      # (54, 2) grid positions, row-major
assert len(POS) == 54


def grid_dist(i, j):
    """Chebyshev distance in grid steps (6 degrees per step)."""
    return int(np.abs(POS[i] - POS[j]).max())


def farthest_point_order(start=None):
    """Greedy maximin order: every prefix covers the field as evenly as possible."""
    centre = POS.mean(axis=0)
    if start is None:
        start = int(np.argmin(((POS - centre) ** 2).sum(axis=1)))
    order = [start]
    d = np.array([np.linalg.norm(POS[i] - POS[start]) for i in range(54)])
    while len(order) < 54:
        nxt = int(np.argmax(np.where(np.isin(np.arange(54), order), -1, d)))
        order.append(nxt)
        d = np.minimum(d, np.array([np.linalg.norm(POS[i] - POS[nxt]) for i in range(54)]))
    return order
