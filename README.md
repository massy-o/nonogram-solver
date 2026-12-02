# nonogram-solver

An exact nonogram solver for the make.fun competition
[nonogram-solver-01-run-20261202](https://make.fun/competitions/nonogram-solver-01-run-20261202).

[![competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/competitions/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/massy-o/nonogram-solver/rank.svg)](https://make.fun/competitions/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/massy-o/nonogram-solver/reward.svg)](https://make.fun/competitions/nonogram-solver-01-run-20261202)

## How it works

`main.ts` is a single self-contained program (plain JavaScript, Node
built-ins only). For every puzzle in the input directory it:

1. Parses the row and column clues.
2. Runs exact line analysis — a forward/backward dynamic program over
   (cell, block) states that computes, for every cell of a line, whether
   some completion of the clue fills it and whether some completion
   leaves it empty — and propagates the forced cells across all rows
   and columns to a fixed point.
3. Searches the remaining cells with full probing (each open cell is
   tentatively set both ways and propagated; a refuted value is forced
   the other way) and depth-first branching, choosing the line with the
   fewest completions (counted by a capped DP) or the tightest cell.
4. Falls back to a deterministic local search — whole-line
   nearest-completion descent (a min-cost line DP) followed by seeded
   simulated annealing on the same exact distance — and always emits a
   format-valid grid, even for a puzzle it cannot finish.

All budgets are counted in work (lines analysed, nodes visited, flips),
never in wall-clock time, and the only randomness is a generator seeded
from the puzzle itself, so two runs over the same input produce
byte-identical output.

## Local result

On the kit's practice set the solver completes 6 of the 10 puzzles
(score 600,000 against the house line-guess baseline's 200,000) in
about 16 seconds of single-CPU time.
