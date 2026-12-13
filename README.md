# maze-solver

Shortest-path maze solving in pure Python (standard library only): BFS,
A\* with a Manhattan heuristic, and Dijkstra over weighted terrain, plus a
seeded random maze generator and a small CLI.

## Maze format

```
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
```

| Character | Meaning |
|-----------|---------|
| `#` | wall |
| `.` or space | open cell, cost 1 |
| `1`–`9` | open cell whose entry cost is the digit |
| `S` | start (exactly one) |
| `G` | goal (exactly one) |

Rows may be ragged; missing cells count as walls. Movement is
4-directional.

## Algorithms

- **BFS** — shortest path in steps; ignores digit costs.
- **A\*** — shortest path in steps, guided by Manhattan distance. Ties on
  `f` break toward the deeper node, which usually expands fewer cells than
  BFS. The heuristic is admissible and consistent for unit-cost grids, so
  the returned path is optimal.
- **Dijkstra** — minimum-cost path honouring digit entry costs (path cost
  is the sum of entry costs of every cell after the start). On an
  unweighted maze all three return the same step count.

Every solve returns the path, its cost, and how many cells were expanded,
so the algorithms can be compared honestly rather than by wall time alone.

## Usage

```bash
python3 cli.py                 # solve the built-in sample with A*
python3 cli.py maze.txt --algo bfs
cat maze.txt | python3 cli.py - --algo dijkstra
python3 cli.py --generate 30x20 --seed 42 --braid 0.3
python3 cli.py --benchmark
```

The generator uses the recursive-backtracker algorithm: `--generate WxH`
makes a maze of W × H cells (rendered as a `2H+1` × `2W+1` grid) with the
start top-left and the goal bottom-right. `--braid` (0–1) is the
probability of knocking down a wall at each dead end; 0 gives a perfect
maze with exactly one route between any two cells, higher values add loops
and shortcuts. `--seed` makes generation reproducible.

As a library:

```python
from maze import parse_maze, solve, generate, render

maze = parse_maze(generate(25, 25, seed=1, braid=0.2))
result = solve(maze, "astar")
print(result.steps, result.cost, result.expanded)
print(render(maze, result))
```

## Benchmark

Generated mazes (recursive backtracker, braid 0.2), 5 seeds per size,
median of runs, CPython on a shared 1.5-CPU VM:

| cells | grid | algorithm | ms | expanded | steps |
|------:|------|-----------|---:|---------:|------:|
| 100 | 21×21 | bfs | 0.32 | 184 | 108 |
| 100 | 21×21 | astar | 0.40 | 162 | 108 |
| 100 | 21×21 | dijkstra | 0.46 | 184 | 108 |
| 625 | 51×51 | bfs | 1.72 | 962 | 196 |
| 625 | 51×51 | astar | 1.42 | 602 | 196 |
| 625 | 51×51 | dijkstra | 2.60 | 962 | 196 |
| 2,500 | 101×101 | bfs | 7.56 | 4,002 | 584 |
| 2,500 | 101×101 | astar | 7.83 | 2,942 | 584 |
| 2,500 | 101×101 | dijkstra | 11.38 | 4,002 | 584 |
| 10,000 | 201×201 | bfs | 35.69 | 19,692 | 1,064 |
| 10,000 | 201×201 | astar | 52.50 | 19,041 | 1,064 |
| 10,000 | 201×201 | dijkstra | 59.05 | 19,692 | 1,064 |

Honest reading: A\* consistently expands fewer cells (about 25–35% fewer
at mid sizes), but in Python the heap overhead eats the win — BFS is as
fast or faster in wall time at every size tested, and clearly faster on
the largest mazes, where the goal is far and the heuristic prunes little.
Dijkstra expands exactly what BFS does on unweighted grids and pays heap
cost on top; it only earns its keep when digit costs matter. All three
agree on the optimal step count, which the test suite checks across 90
generated mazes.

## Tests

```bash
python3 -m unittest discover -s tests
```

25 tests: parsing errors (empty, missing/duplicate start or goal, unknown
characters), unsolvable mazes, BFS/A\* optimality agreement and
Dijkstra-vs-brute-force on weighted grids, generator connectivity,
perfect-maze uniqueness (open graph is a tree), and braiding creating
loops.

## License

MIT — see [LICENSE](LICENSE).
