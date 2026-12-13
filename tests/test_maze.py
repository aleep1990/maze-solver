import itertools
import os
import sys
import unittest
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from maze import (  # noqa: E402
    MazeError,
    generate,
    parse_maze,
    render,
    solve,
    solve_astar,
    solve_bfs,
    solve_dijkstra,
)

SIMPLE = """\
#####
#S..#
##.##
#..G#
#####
"""

UNSOLVABLE = """\
#####
#S#.#
##.##
#.#G#
#####
"""

WEIGHTED = """\
#######
#S999G#
#.###.#
#.....#
#######
"""


def brute_force_min_cost(maze):
    """Exhaustive DFS over simple paths; only sane on tiny grids."""
    best = None
    stack = [(maze.start, 0, frozenset([maze.start]))]
    while stack:
        cell, cost, seen = stack.pop()
        if best is not None and cost >= best:
            continue
        if cell == maze.goal:
            best = cost
            continue
        for nb in maze.neighbours(*cell):
            if nb not in seen:
                stack.append((nb, cost + maze.cost(*nb), seen | {nb}))
    return best


def reachable_open_cells(maze):
    seen = {maze.start}
    queue = deque([maze.start])
    while queue:
        cell = queue.popleft()
        for nb in maze.neighbours(*cell):
            if nb not in seen:
                seen.add(nb)
                queue.append(nb)
    return seen


class TestParsing(unittest.TestCase):
    def test_simple_parse(self):
        maze = parse_maze(SIMPLE)
        self.assertEqual(maze.start, (1, 1))
        self.assertEqual(maze.goal, (3, 3))
        self.assertEqual(maze.height, 5)
        self.assertEqual(maze.width, 5)
        self.assertEqual(maze.cost(0, 0), 0)
        self.assertEqual(maze.cost(1, 2), 1)

    def test_digit_costs(self):
        maze = parse_maze(WEIGHTED)
        self.assertEqual(maze.cost(1, 2), 9)
        self.assertEqual(maze.cost(3, 1), 1)

    def test_space_is_open(self):
        maze = parse_maze("S G")
        self.assertTrue(solve_bfs(maze).solved)
        self.assertEqual(solve_bfs(maze).steps, 2)

    def test_ragged_rows_treated_as_walls(self):
        maze = parse_maze("S..\n#\n..G")
        self.assertEqual(maze.cost(1, 1), 0)
        self.assertEqual(maze.cost(1, 5), 0)
        self.assertEqual(maze.cost(-1, 0), 0)

    def test_empty_rejected(self):
        for text in ("", "\n\n", "   \n  "):
            with self.assertRaises(MazeError):
                parse_maze(text)

    def test_missing_start_or_goal(self):
        with self.assertRaises(MazeError):
            parse_maze("###\n#G#\n###")
        with self.assertRaises(MazeError):
            parse_maze("###\n#S#\n###")

    def test_duplicate_start_or_goal(self):
        with self.assertRaises(MazeError):
            parse_maze("SSG")
        with self.assertRaises(MazeError):
            parse_maze("SGG")

    def test_unknown_character(self):
        with self.assertRaises(MazeError):
            parse_maze("S?G")
        with self.assertRaises(MazeError):
            parse_maze("S0G")  # zero is not a valid cost


class TestSolving(unittest.TestCase):
    def test_all_algorithms_solve_simple(self):
        maze = parse_maze(SIMPLE)
        for name in ("bfs", "astar", "dijkstra"):
            result = solve(maze, name)
            self.assertTrue(result.solved, name)
            self.assertEqual(result.steps, 4, name)
            self.assertEqual(result.cost, 4, name)
            self.assertEqual(result.path[0], maze.start)
            self.assertEqual(result.path[-1], maze.goal)

    def test_path_is_contiguous_and_open(self):
        maze = parse_maze(generate(20, 15, seed=7, braid=0.4))
        result = solve_astar(maze)
        for (r1, c1), (r2, c2) in zip(result.path, result.path[1:]):
            self.assertEqual(abs(r1 - r2) + abs(c1 - c2), 1)
            self.assertGreater(maze.cost(r2, c2), 0)

    def test_unsolvable(self):
        maze = parse_maze(UNSOLVABLE)
        for name in ("bfs", "astar", "dijkstra"):
            result = solve(maze, name)
            self.assertFalse(result.solved, name)
            self.assertEqual(result.path, ())
            self.assertEqual(result.steps, 0)
            self.assertGreater(result.expanded, 0)

    def test_unknown_algorithm(self):
        with self.assertRaises(MazeError):
            solve(parse_maze(SIMPLE), "dfs")

    def test_weighted_prefers_cheap_detour(self):
        # Direct route costs 9+9+9+1 = 28; the long way round costs 8.
        maze = parse_maze(WEIGHTED)
        result = solve_dijkstra(maze)
        self.assertEqual(result.cost, 8)
        self.assertEqual(result.steps, 8)
        # BFS minimises steps instead and takes the expensive shortcut.
        bfs = solve_bfs(maze)
        self.assertEqual(bfs.steps, 4)
        self.assertEqual(bfs.cost, 28)

    def test_dijkstra_matches_brute_force(self):
        grids = [
            WEIGHTED,
            "S29\n191\n11G",
            "S555G\n5###5\n11111",
            "S1#9G\n219#1\n#111#\n99#1G".replace("G\n", ".\n", 1),
        ]
        for text in grids:
            maze = parse_maze(text)
            expected = brute_force_min_cost(maze)
            result = solve_dijkstra(maze)
            if expected is None:
                self.assertFalse(result.solved, text)
            else:
                self.assertEqual(result.cost, expected, text)

    def test_bfs_astar_optimality_agreement(self):
        for seed, size, braid in itertools.product(
                range(10), (5, 12, 30), (0.0, 0.5, 1.0)):
            maze = parse_maze(generate(size, size, seed=seed, braid=braid))
            bfs = solve_bfs(maze)
            astar = solve_astar(maze)
            dijkstra = solve_dijkstra(maze)
            self.assertTrue(bfs.solved)
            self.assertEqual(bfs.steps, astar.steps, (seed, size, braid))
            self.assertEqual(bfs.cost, dijkstra.cost, (seed, size, braid))

    def test_astar_expands_no_more_than_bfs_on_open_grid(self):
        rows = ["S" + "." * 19] + ["." * 20] * 18 + ["." * 19 + "G"]
        maze = parse_maze("\n".join(rows))
        self.assertLessEqual(solve_astar(maze).expanded,
                             solve_bfs(maze).expanded)
        self.assertEqual(solve_astar(maze).steps, 38)


class TestGenerator(unittest.TestCase):
    def test_dimensions_and_endpoints(self):
        text = generate(10, 6, seed=1)
        lines = text.strip().splitlines()
        self.assertEqual(len(lines), 13)
        self.assertTrue(all(len(line) == 21 for line in lines))
        maze = parse_maze(text)
        self.assertEqual(maze.start, (1, 1))
        self.assertEqual(maze.goal, (11, 19))

    def test_seed_reproducible(self):
        self.assertEqual(generate(8, 8, seed=42), generate(8, 8, seed=42))
        self.assertNotEqual(generate(8, 8, seed=42), generate(8, 8, seed=43))

    def test_fully_connected(self):
        for seed in range(8):
            for braid in (0.0, 0.3, 1.0):
                maze = parse_maze(generate(15, 11, seed=seed, braid=braid))
                open_cells = {(r, c)
                              for r in range(maze.height)
                              for c in range(maze.width)
                              if maze.cost(r, c)}
                self.assertEqual(reachable_open_cells(maze), open_cells,
                                 (seed, braid))

    def test_perfect_maze_unique_route(self):
        # In a perfect maze the open graph is a tree: edges == nodes - 1.
        maze = parse_maze(generate(12, 12, seed=3))
        nodes = [(r, c) for r in range(maze.height)
                 for c in range(maze.width) if maze.cost(r, c)]
        edges = sum(1 for cell in nodes
                    for nb in maze.neighbours(*cell) if nb > cell)
        self.assertEqual(edges, len(nodes) - 1)

    def test_braid_creates_loops(self):
        maze = parse_maze(generate(20, 20, seed=5, braid=1.0))
        nodes = [(r, c) for r in range(maze.height)
                 for c in range(maze.width) if maze.cost(r, c)]
        edges = sum(1 for cell in nodes
                    for nb in maze.neighbours(*cell) if nb > cell)
        self.assertGreater(edges, len(nodes) - 1)

    def test_invalid_arguments(self):
        with self.assertRaises(MazeError):
            generate(0, 5)
        with self.assertRaises(MazeError):
            generate(5, 5, braid=1.5)
        with self.assertRaises(MazeError):
            generate(5, 5, braid=-0.1)

    def test_single_cell(self):
        # 1x1: start and goal would collide, so goal overwrites start and
        # parsing must complain rather than silently succeed.
        with self.assertRaises(MazeError):
            parse_maze(generate(1, 1, seed=0))


class TestRender(unittest.TestCase):
    def test_render_marks_path(self):
        maze = parse_maze(SIMPLE)
        out = render(maze, solve_bfs(maze))
        self.assertIn("*", out)
        self.assertIn("S", out)
        self.assertIn("G", out)
        self.assertEqual(out.count("*"), 3)  # interior path cells

    def test_render_without_result(self):
        maze = parse_maze(SIMPLE)
        self.assertNotIn("*", render(maze))


if __name__ == "__main__":
    unittest.main()
