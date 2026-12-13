#!/usr/bin/env python3
"""Command-line interface for the maze solver.

Examples
--------
Solve a maze from a file::

    python3 cli.py maze.txt
    python3 cli.py maze.txt --algo bfs

Generate one and solve it::

    python3 cli.py --generate 30x20 --seed 42 --braid 0.3

Compare the algorithms on generated mazes::

    python3 cli.py --benchmark
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

from maze import ALGORITHMS, MazeError, generate, parse_maze, render, solve

SAMPLE = """\
###############
#S....#.......#
#.###.#.#####.#
#...#...#...#.#
###.#####.#.#.#
#.....#...#.#.#
#.###.#####.#.#
#.#...#.....#.#
#.#.#######.#.#
#...#.....#..G#
###############
"""


def _parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = text.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"size must look like WIDTHxHEIGHT, got {text!r}") from None


def run_benchmark(sizes=(10, 25, 50, 100), repeats=5, braid=0.2) -> str:
    """Time every algorithm on generated mazes; return a text table."""
    lines = [
        f"Generated mazes (recursive backtracker, braid={braid}), "
        f"{repeats} seeds per size, median of runs",
        f"{'cells':>10} {'grid':>9} {'algo':<9} {'ms':>9} "
        f"{'expanded':>10} {'steps':>8}",
    ]
    for size in sizes:
        mazes = [parse_maze(generate(size, size, seed=1000 + i, braid=braid))
                 for i in range(repeats)]
        for name in ("bfs", "astar", "dijkstra"):
            times, expanded, steps = [], [], []
            for maze in mazes:
                t0 = time.perf_counter()
                result = solve(maze, name)
                times.append((time.perf_counter() - t0) * 1000)
                expanded.append(result.expanded)
                steps.append(result.steps)
            lines.append(
                f"{size * size:>10} {2 * size + 1:>4}x{2 * size + 1:<4} "
                f"{name:<9} {statistics.median(times):>9.2f} "
                f"{statistics.median(expanded):>10.0f} "
                f"{statistics.median(steps):>8.0f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Solve ASCII mazes with BFS, A*, or Dijkstra.")
    parser.add_argument("file", nargs="?",
                        help="maze file ('-' for stdin); omit for a sample")
    parser.add_argument("--algo", choices=sorted(ALGORITHMS), default="astar",
                        help="algorithm to use (default: astar)")
    parser.add_argument("--generate", type=_parse_size, metavar="WxH",
                        help="generate a random maze of W x H cells and solve it")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed for --generate (reproducible mazes)")
    parser.add_argument("--braid", type=float, default=0.0,
                        help="dead-end removal probability 0..1 for --generate")
    parser.add_argument("--benchmark", action="store_true",
                        help="compare algorithms on generated mazes and exit")
    parser.add_argument("--no-render", action="store_true",
                        help="print stats only, not the solved maze")
    args = parser.parse_args(argv)

    if args.benchmark:
        print(run_benchmark())
        return 0

    try:
        if args.generate:
            width, height = args.generate
            text = generate(width, height, seed=args.seed, braid=args.braid)
        elif args.file == "-":
            text = sys.stdin.read()
        elif args.file:
            with open(args.file, encoding="utf-8") as fh:
                text = fh.read()
        else:
            text = SAMPLE
        maze = parse_maze(text)
    except (MazeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    result = solve(maze, args.algo)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    if not args.no_render:
        print(render(maze, result))
        print()
    if result.solved:
        print(f"algorithm : {result.algorithm}")
        print(f"steps     : {result.steps}")
        print(f"path cost : {result.cost}")
        print(f"expanded  : {result.expanded} cells")
        print(f"time      : {elapsed_ms:.2f} ms")
        return 0
    print(f"no path from S to G ({result.expanded} cells expanded)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
