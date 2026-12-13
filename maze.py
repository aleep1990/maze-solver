"""Shortest-path maze solver: BFS, A*, and Dijkstra over ASCII grids.

Grid format
-----------
``#``        wall
``.`` / `` ``  open cell, cost 1
``1``-``9``  open cell whose entry cost is the digit (weighted terrain)
``S``        start (exactly one)
``G``        goal (exactly one)

Rows may be ragged; missing cells are treated as walls.  Movement is
4-directional.  BFS and A* treat every open cell as cost 1 and return a
shortest path measured in steps.  Dijkstra honours digit costs (the cost of
a path is the sum of the entry costs of every cell after the start) and
returns a minimum-cost path.  On an unweighted maze all three agree.

Pure standard library, no dependencies.
"""

from __future__ import annotations

import heapq
import random
from collections import deque
from dataclasses import dataclass, field

__all__ = [
    "Maze",
    "MazeError",
    "SolveResult",
    "parse_maze",
    "solve_bfs",
    "solve_astar",
    "solve_dijkstra",
    "solve",
    "generate",
    "render",
    "ALGORITHMS",
]

WALL = "#"
START = "S"
GOAL = "G"
_OPEN = {".", " ", START, GOAL}
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class MazeError(ValueError):
    """Raised when maze text is malformed."""


@dataclass(frozen=True)
class Maze:
    """A parsed maze. ``costs[r][c]`` is 0 for a wall, else the entry cost."""

    rows: tuple[str, ...]
    costs: tuple[tuple[int, ...], ...]
    start: tuple[int, int]
    goal: tuple[int, int]

    @property
    def height(self) -> int:
        return len(self.rows)

    @property
    def width(self) -> int:
        return max((len(r) for r in self.rows), default=0)

    def cost(self, r: int, c: int) -> int:
        """Entry cost of a cell, or 0 if it is a wall / out of bounds."""
        if 0 <= r < len(self.costs) and 0 <= c < len(self.costs[r]):
            return self.costs[r][c]
        return 0

    def neighbours(self, r: int, c: int):
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if self.cost(nr, nc):
                yield nr, nc


@dataclass(frozen=True)
class SolveResult:
    """Outcome of a solve. ``path`` is empty when no route exists."""

    algorithm: str
    path: tuple[tuple[int, int], ...] = ()
    cost: int = 0
    expanded: int = 0

    @property
    def solved(self) -> bool:
        return bool(self.path)

    @property
    def steps(self) -> int:
        """Number of moves along the path (0 when unsolved)."""
        return max(0, len(self.path) - 1)


def parse_maze(text: str) -> Maze:
    """Parse ASCII maze text into a :class:`Maze`.

    Raises :class:`MazeError` on empty input, unknown characters, or a
    missing/duplicated start or goal.
    """
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        raise MazeError("maze is empty")

    start = goal = None
    costs: list[tuple[int, ...]] = []
    for r, line in enumerate(lines):
        row: list[int] = []
        for c, ch in enumerate(line):
            if ch == WALL:
                row.append(0)
            elif ch in _OPEN:
                row.append(1)
                if ch == START:
                    if start is not None:
                        raise MazeError(
                            f"multiple starts: {start} and {(r, c)}")
                    start = (r, c)
                elif ch == GOAL:
                    if goal is not None:
                        raise MazeError(
                            f"multiple goals: {goal} and {(r, c)}")
                    goal = (r, c)
            elif ch.isdigit() and ch != "0":
                row.append(int(ch))
            else:
                raise MazeError(f"unknown character {ch!r} at {(r, c)}")
        costs.append(tuple(row))

    if start is None:
        raise MazeError("maze has no start 'S'")
    if goal is None:
        raise MazeError("maze has no goal 'G'")
    return Maze(tuple(lines), tuple(costs), start, goal)


def _reconstruct(parent: dict, goal: tuple[int, int]) -> tuple:
    path = [goal]
    while path[-1] in parent:
        path.append(parent[path[-1]])
    path.reverse()
    return tuple(path)


def _path_cost(maze: Maze, path: tuple) -> int:
    return sum(maze.cost(r, c) for r, c in path[1:])


def solve_bfs(maze: Maze) -> SolveResult:
    """Breadth-first search: shortest path in steps, ignores digit costs."""
    parent: dict = {}
    seen = {maze.start}
    queue = deque([maze.start])
    expanded = 0
    while queue:
        cell = queue.popleft()
        expanded += 1
        if cell == maze.goal:
            path = _reconstruct(parent, cell)
            return SolveResult("bfs", path, _path_cost(maze, path), expanded)
        for nb in maze.neighbours(*cell):
            if nb not in seen:
                seen.add(nb)
                parent[nb] = cell
                queue.append(nb)
    return SolveResult("bfs", (), 0, expanded)


def solve_astar(maze: Maze) -> SolveResult:
    """A* with a Manhattan heuristic: shortest path in steps.

    The heuristic is admissible and consistent for unit-cost 4-directional
    movement, so the first time the goal is popped its path is optimal.
    Ties on f are broken toward the larger g (deeper node), which typically
    expands fewer cells than BFS on open grids.
    """
    gr, gc = maze.goal

    def h(cell: tuple[int, int]) -> int:
        return abs(cell[0] - gr) + abs(cell[1] - gc)

    parent: dict = {}
    g_score = {maze.start: 0}
    counter = 0
    heap = [(h(maze.start), 0, counter, maze.start)]
    closed: set = set()
    expanded = 0
    while heap:
        _, neg_g, _, cell = heapq.heappop(heap)
        if cell in closed:
            continue
        closed.add(cell)
        expanded += 1
        if cell == maze.goal:
            path = _reconstruct(parent, cell)
            return SolveResult("astar", path, _path_cost(maze, path), expanded)
        g = -neg_g
        for nb in maze.neighbours(*cell):
            ng = g + 1
            if ng < g_score.get(nb, 1 << 62):
                g_score[nb] = ng
                parent[nb] = cell
                counter += 1
                heapq.heappush(heap, (ng + h(nb), -ng, counter, nb))
    return SolveResult("astar", (), 0, expanded)


def solve_dijkstra(maze: Maze) -> SolveResult:
    """Dijkstra over digit entry costs: minimum-cost path."""
    parent: dict = {}
    dist = {maze.start: 0}
    counter = 0
    heap = [(0, counter, maze.start)]
    closed: set = set()
    expanded = 0
    while heap:
        d, _, cell = heapq.heappop(heap)
        if cell in closed:
            continue
        closed.add(cell)
        expanded += 1
        if cell == maze.goal:
            path = _reconstruct(parent, cell)
            return SolveResult("dijkstra", path, d, expanded)
        for nb in maze.neighbours(*cell):
            nd = d + maze.cost(*nb)
            if nd < dist.get(nb, 1 << 62):
                dist[nb] = nd
                parent[nb] = cell
                counter += 1
                heapq.heappush(heap, (nd, counter, nb))
    return SolveResult("dijkstra", (), 0, expanded)


ALGORITHMS = {
    "bfs": solve_bfs,
    "astar": solve_astar,
    "dijkstra": solve_dijkstra,
}


def solve(maze: Maze, algorithm: str = "astar") -> SolveResult:
    """Solve ``maze`` with the named algorithm (``bfs``/``astar``/``dijkstra``)."""
    try:
        fn = ALGORITHMS[algorithm]
    except KeyError:
        raise MazeError(
            f"unknown algorithm {algorithm!r}; "
            f"choose from {sorted(ALGORITHMS)}") from None
    return fn(maze)


def generate(width: int, height: int, seed: int | None = None,
             braid: float = 0.0) -> str:
    """Generate a random maze as ASCII text (recursive backtracker).

    ``width``/``height`` are the dimensions of the cell lattice; the
    rendered grid is ``2*height + 1`` rows by ``2*width + 1`` columns.
    The start is the top-left cell and the goal the bottom-right cell.
    A perfect maze (``braid=0``) has exactly one route between any two
    cells.  ``braid`` in [0, 1] is the probability of knocking down a wall
    at each dead end, creating loops (and shortcuts) as it rises.
    """
    if width < 1 or height < 1:
        raise MazeError("width and height must be >= 1")
    if not 0.0 <= braid <= 1.0:
        raise MazeError("braid must be between 0 and 1")
    rng = random.Random(seed)

    # grid coordinates: cells live at odd rows/cols, walls between them.
    gh, gw = 2 * height + 1, 2 * width + 1
    grid = [[WALL] * gw for _ in range(gh)]
    visited = [[False] * width for _ in range(height)]

    stack = [(0, 0)]
    visited[0][0] = True
    grid[1][1] = "."
    while stack:
        r, c = stack[-1]
        options = []
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and not visited[nr][nc]:
                options.append((nr, nc, dr, dc))
        if not options:
            stack.pop()
            continue
        nr, nc, dr, dc = rng.choice(options)
        grid[2 * r + 1 + dr][2 * c + 1 + dc] = "."
        grid[2 * nr + 1][2 * nc + 1] = "."
        visited[nr][nc] = True
        stack.append((nr, nc))

    if braid:
        for r in range(height):
            for c in range(width):
                gr, gc = 2 * r + 1, 2 * c + 1
                openings = [(dr, dc) for dr, dc in _DIRS
                            if grid[gr + dr][gc + dc] != WALL]
                if len(openings) != 1 or rng.random() >= braid:
                    continue
                walls = [(dr, dc) for dr, dc in _DIRS
                         if 0 < gr + dr < gh - 1 and 0 < gc + dc < gw - 1
                         and grid[gr + dr][gc + dc] == WALL
                         and grid[gr + 2 * dr][gc + 2 * dc] != WALL]
                if walls:
                    dr, dc = rng.choice(walls)
                    grid[gr + dr][gc + dc] = "."

    grid[1][1] = START
    grid[gh - 2][gw - 2] = GOAL
    return "\n".join("".join(row) for row in grid) + "\n"


def render(maze: Maze, result: SolveResult | None = None,
           path_char: str = "*") -> str:
    """Render the maze, marking the solution path (if any) with ``path_char``.

    Start and goal keep their letters; digit cells on the path are also
    overwritten by the marker.
    """
    grid = [list(row) for row in maze.rows]
    if result is not None:
        for r, c in result.path:
            if (r, c) not in (maze.start, maze.goal):
                while c >= len(grid[r]):
                    grid[r].append(" ")
                grid[r][c] = path_char
    return "\n".join("".join(row) for row in grid)
