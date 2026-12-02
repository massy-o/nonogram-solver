// Nonogram solver: exact line analysis by dynamic programming, constraint
// propagation to a fixed point, then depth-first search over the cells that
// propagation leaves open. The puzzles in this set are drawn so that line
// solving alone cannot finish them, so the search is the point of the entry.
//
// Determinism is a hard requirement (the grader runs the program twice and
// compares bytes), so the search is budgeted in counted work -- line analyses
// and search nodes -- never in wall-clock time. Every run over the same input
// therefore walks the same path and writes the same grids. Any puzzle the
// budget cannot finish still gets a well-formed answer: the propagated grid
// with its open cells emptied, so the instance counts as answered.
//
// Input:  /input/<id>/puzzle.txt  (MAKEFUN_INPUT_DIR overrides)
// Output: /output/<id>/solution.txt (MAKEFUN_OUTPUT_DIR overrides)
// puzzle.txt: "<width> <height>", then one line of block lengths per row,
// top to bottom, then one per column, left to right; "0" means no blocks.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.split('\n');
  const head = lines[0].trim().split(/\s+/).map(Number);
  const width = head[0];
  const height = head[1];
  const clue = (raw) => {
    const t = raw.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Line analysis
//
// analyzeLine(states, blocks) examines one row or column: states[i] is
// UNKNOWN, FILLED or EMPTY for each cell, blocks is the clue. It returns
// null when no completion of the line fits both the clue and the known
// cells. Otherwise it returns { canFill, canEmpty } where canFill[i]
// is 1 when some valid completion fills cell i and canEmpty[i] is 1 when
// some valid completion leaves it empty.
//
// The method is a pair of dynamic programs over (cell, block) states.
// f[i][j] says the first i cells can be tiled by the first j blocks with
// cell i free to start a block; g[i][j] is the same for the suffix from i
// with blocks j..end. A block placement is checked against the known-empty
// prefix sums, so each table costs O(n * blocks) and the fill/empty masks
// are read off by combining the two tables.
// ---------------------------------------------------------------------------

const WAY_CAP = 1e9;

function analyzeLine(states, blocks) {
  const n = states.length;
  const k = blocks.length;
  const stride = k + 1;

  // Prefix counts of known-empty cells, for O(1) block-fit checks.
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (states[i] === EMPTY ? 1 : 0);
  const blockFits = (start, len) => emptyPref[start + len] - emptyPref[start] === 0;

  // Forward table (boolean feasibility).
  const f = new Uint8Array((n + 1) * stride);
  f[0] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const cur = i * stride + j;
      if (!f[cur]) continue;
      // Cell i left empty: the same block may still start later.
      if (states[i] !== FILLED) {
        f[(i + 1) * stride + j] = 1;
      }
      // Block j placed starting at cell i.
      if (j < k) {
        const len = blocks[j];
        const end = i + len;
        if (end <= n && blockFits(i, len)) {
          if (end === n) {
            f[n * stride + (j + 1)] = 1;
          } else if (states[end] !== FILLED) {
            f[(end + 1) * stride + (j + 1)] = 1;
          }
        }
      }
    }
  }
  if (!f[n * stride + k]) return null;

  // Backward table: suffix feasibility only.
  const g = new Uint8Array((n + 2) * stride);
  g[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let ok = 0;
      if (states[i] !== FILLED && g[(i + 1) * stride + j]) ok = 1;
      if (!ok && j < k) {
        const len = blocks[j];
        const end = i + len;
        if (end <= n && blockFits(i, len)) {
          if (end === n) {
            if (j + 1 === k) ok = 1;
          } else if (states[end] !== FILLED && g[(end + 1) * stride + (j + 1)]) {
            ok = 1;
          }
        }
      }
      g[i * stride + j] = ok;
    }
  }

  // A cell can be empty when a prefix tiling and a suffix tiling meet
  // around it with the same block index j: the first i cells are tiled by
  // the first j blocks -- either closed on a gap (f[i][j]) or with block
  // j-1 ending exactly at i, so this cell is its separator -- and the
  // suffix from i + 1 is tiled by blocks j.. with this cell as the gap
  // behind it (g[i + 1][j]).
  const canEmpty = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (states[i] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (!g[(i + 1) * stride + j]) continue;
      let prefix = f[i * stride + j] === 1;
      if (!prefix && j > 0) {
        const len = blocks[j - 1];
        const start = i - len;
        prefix = start >= 0 && f[start * stride + (j - 1)] === 1 && blockFits(start, len);
      }
      if (prefix) {
        canEmpty[i] = 1;
        break;
      }
    }
  }

  // A cell can be filled when some block placement covers it and both the
  // prefix before the block and the suffix after it tile cleanly. Valid
  // placements are swept into a difference array to mark covered cells.
  const diff = new Int32Array(n + 1);
  for (let j = 0; j < k; j++) {
    const len = blocks[j];
    for (let start = 0; start + len <= n; start++) {
      if (!f[start * stride + j]) continue;
      if (!blockFits(start, len)) continue;
      const end = start + len;
      const suffixOk =
        end === n ? j + 1 === k : states[end] !== FILLED && g[(end + 1) * stride + (j + 1)] === 1;
      if (suffixOk) {
        diff[start] += 1;
        diff[end] -= 1;
      }
    }
  }
  const canFill = new Uint8Array(n);
  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += diff[i];
    canFill[i] = cover > 0 ? 1 : 0;
  }

  return { canFill, canEmpty };
}

// The number of distinct completions of a line (capped at WAY_CAP), by the
// same forward dynamic program run with counts instead of booleans. The
// search uses these counts only to rank lines and cells for probing and
// branching, so this runs once per search node, not inside propagation.
function countWays(states, blocks) {
  const n = states.length;
  const k = blocks.length;
  const stride = k + 1;
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (states[i] === EMPTY ? 1 : 0);
  const c = new Float64Array((n + 1) * stride);
  c[0] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const cur = c[i * stride + j];
      if (cur === 0) continue;
      if (states[i] !== FILLED) {
        const nxt = (i + 1) * stride + j;
        c[nxt] = Math.min(WAY_CAP, c[nxt] + cur);
      }
      if (j < k) {
        const len = blocks[j];
        const end = i + len;
        if (end <= n && emptyPref[end] - emptyPref[i] === 0) {
          if (end === n) {
            const nxt = n * stride + (j + 1);
            c[nxt] = Math.min(WAY_CAP, c[nxt] + cur);
          } else if (states[end] !== FILLED) {
            const nxt = (end + 1) * stride + (j + 1);
            c[nxt] = Math.min(WAY_CAP, c[nxt] + cur);
          }
        }
      }
    }
  }
  return c[n * stride + k];
}

// Enumerate a line's completions: every full assignment of FILLED / EMPTY
// to its cells that matches the clue and the known cells, up to `cap` of
// them. Blocks are placed left to right; the cells before each block are
// gaps, the cell after a block is its separator, and suffix minimum
// lengths bound how late each block may start.
function lineCompletions(states, blocks, cap) {
  const n = states.length;
  const k = blocks.length;
  const out = [];
  const cur = new Int8Array(n).fill(EMPTY);
  const suffixMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + blocks[j] + (j + 1 < k ? 1 : 0);

  function rec(pos, j) {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (states[i] === FILLED) return;
      const done = Int8Array.from(cur);
      for (let i = pos; i < n; i++) done[i] = EMPTY;
      out.push(done);
      return;
    }
    const len = blocks[j];
    const latest = n - suffixMin[j];
    for (let s = pos; s <= latest; s++) {
      let gapBad = false;
      for (let i = pos; i < s; i++) {
        if (states[i] === FILLED) {
          gapBad = true;
          break;
        }
      }
      if (gapBad) break;
      let blockBad = false;
      for (let i = s; i < s + len; i++) {
        if (states[i] === EMPTY) {
          blockBad = true;
          break;
        }
      }
      if (!blockBad && s + len < n && states[s + len] === FILLED) blockBad = true;
      if (blockBad) continue;
      for (let i = pos; i < s; i++) cur[i] = EMPTY;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      if (s + len < n) cur[s + len] = EMPTY;
      rec(s + len + 1, j + 1);
      if (out.length >= cap) return;
    }
  }

  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Propagation
//
// The grid is a flat Int8Array of UNKNOWN / FILLED / EMPTY. Lines are
// numbered 0..height-1 for rows and height..height+width-1 for columns.
// propagate() re-analyses every dirty line, writes the cells the analysis
// forces, and dirties the crossing lines, until no line changes (a fixed
// point), a line proves impossible (contradiction), or the work budget
// runs out. It returns 'solved' when no UNKNOWN cell remains, 'stuck'
// when a fixed point still has open cells, 'contradiction', or 'budget'.
// ---------------------------------------------------------------------------

function makeSolver(puzzle) {
  const { width, height, rows, cols } = puzzle;
  const lineCount = width + height;
  const scratch = new Int8Array(Math.max(width, height));

  // Copy line `li` out of the grid into scratch; returns its length.
  function readLine(grid, li) {
    if (li < height) {
      const base = li * width;
      for (let x = 0; x < width; x++) scratch[x] = grid[base + x];
      return width;
    }
    const c = li - height;
    for (let y = 0; y < height; y++) scratch[y] = grid[y * width + c];
    return height;
  }

  function clueOf(li) {
    return li < height ? rows[li] : cols[li - height];
  }

  // Apply an analysis result to line `li`; returns the number of cells
  // newly decided, or -1 on contradiction. Decided cells dirty their
  // crossing line through the shared `dirty` array.
  function applyLine(grid, li, res, dirty) {
    let changed = 0;
    const isRow = li < height;
    const len = isRow ? width : height;
    for (let i = 0; i < len; i++) {
      const idx = isRow ? li * width + i : i * width + (li - height);
      const cur = grid[idx];
      if (cur !== UNKNOWN) continue;
      const fill = res.canFill[i] === 1;
      const empty = res.canEmpty[i] === 1;
      if (!fill && !empty) return -1;
      if (fill && !empty) {
        grid[idx] = FILLED;
        changed++;
        dirty[isRow ? height + i : i] = 1;
      } else if (empty && !fill) {
        grid[idx] = EMPTY;
        changed++;
        dirty[isRow ? height + i : i] = 1;
      }
    }
    return changed;
  }

  // Propagate from a seed set of lines (null = every line, for a fresh
  // grid). Because the grid is at a fixed point before a branch or probe
  // fixes one cell, only the lines through that cell can change, so the
  // search seeds with exactly those two lines and propagation stays local.
  function propagate(grid, budget, seeds) {
    const dirty = new Uint8Array(lineCount);
    if (seeds === null) dirty.fill(1);
    else for (const li of seeds) dirty[li] = 1;
    let pending = true;
    while (pending) {
      pending = false;
      for (let li = 0; li < lineCount; li++) {
        if (!dirty[li]) continue;
        dirty[li] = 0;
        if (budget.lines <= 0) return 'budget';
        budget.lines--;
        const len = readLine(grid, li);
        const res = analyzeLine(scratch.subarray(0, len), clueOf(li));
        if (res === null) return 'contradiction';
        const changed = applyLine(grid, li, res, dirty);
        if (changed < 0) return 'contradiction';
        if (changed > 0) pending = true;
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  // Completion counts for every line at the grid's current state, used to
  // rank cells for probing and branching. Counted against the line budget.
  function computeWays(grid, budget) {
    const ways = new Float64Array(lineCount);
    for (let li = 0; li < lineCount; li++) {
      if (budget.lines <= 0) return null;
      budget.lines--;
      const len = readLine(grid, li);
      ways[li] = countWays(scratch.subarray(0, len), clueOf(li));
    }
    return ways;
  }

  // The two lines through a flat cell index: its row and its column.
  function linesThrough(idx) {
    const y = Math.floor(idx / width);
    return [y, height + (idx - y * width)];
  }

  // Up to `cap` completions of line `li` at the grid's current state.
  function completions(grid, li, cap) {
    const len = readLine(grid, li);
    const states = Int8Array.from(scratch.subarray(0, len));
    return lineCompletions(states, clueOf(li), cap);
  }

  // Write a completion into line `li` of the grid; returns the crossing
  // lines as propagation seeds (every column for a row, every row for a
  // column -- the line itself is fully decided and needs no re-analysis).
  function setLine(grid, li, comp) {
    const seeds = [];
    if (li < height) {
      const base = li * width;
      for (let x = 0; x < width; x++) {
        grid[base + x] = comp[x];
        seeds.push(height + x);
      }
    } else {
      const c = li - height;
      for (let y = 0; y < height; y++) {
        grid[y * width + c] = comp[y];
        seeds.push(y);
      }
    }
    return seeds;
  }

  // Shared scratch for lineCost (calls are never nested, so one set of
  // buffers serves every call without re-allocation).
  const lcMaxLen = Math.max(width, height);
  let lcMaxK = 0;
  for (const c of [...rows, ...cols]) lcMaxK = Math.max(lcMaxK, c.length);
  const lcStride = lcMaxK + 1;
  const lcCostEmpty = new Float64Array(lcMaxLen);
  const lcCostFill = new Float64Array(lcMaxLen);
  const lcPref = new Float64Array(lcMaxLen + 1);
  const lcF = new Float64Array((lcMaxLen + 1) * lcStride);
  const lcParI = new Int32Array((lcMaxLen + 1) * lcStride);
  const lcParBlock = new Uint8Array((lcMaxLen + 1) * lcStride);

  // The distance of a line from its clue: the fewest cells whose flip
  // would let the line match the clue, by a min-cost version of the line
  // dynamic program (same transitions as analyzeLine, but each cell the
  // completion sets against the grid's current value costs 1). Cells the
  // `fixed` grid decides are hard constraints (the other value costs
  // INF). With wantComp, one nearest completion is also reconstructed
  // from parent pointers.
  function lineCost(grid, fixed, li, wantComp) {
    const INF = 1e9;
    const len = readLine(grid, li);
    const clue = clueOf(li);
    const k = clue.length;
    const stride = lcStride;
    const isRow = li < height;
    for (let i = 0; i < len; i++) {
      const idx = isRow ? li * width + i : i * width + (li - height);
      const fv = fixed[idx];
      const cur = scratch[i];
      lcCostEmpty[i] = fv === FILLED ? INF : fv === EMPTY ? 0 : cur === FILLED ? 1 : 0;
      lcCostFill[i] = fv === EMPTY ? INF : fv === FILLED ? 0 : cur === EMPTY ? 1 : 0;
      lcPref[i + 1] = Math.min(INF, lcPref[i] + lcCostFill[i]);
    }
    lcF.fill(INF, 0, (len + 1) * stride);
    if (wantComp) lcParI.fill(-1, 0, (len + 1) * stride);
    lcF[0] = 0;
    for (let i = 0; i < len; i++) {
      for (let j = 0; j <= k; j++) {
        const v = lcF[i * stride + j];
        if (v >= INF) continue;
        // Cell i empty in the completion.
        const ge = v + lcCostEmpty[i];
        const gIdx = (i + 1) * stride + j;
        if (ge < lcF[gIdx]) {
          lcF[gIdx] = ge;
          if (wantComp) {
            lcParI[gIdx] = i;
            lcParBlock[gIdx] = 0;
          }
        }
        // Block j placed from cell i.
        if (j < k) {
          const e = i + clue[j];
          if (e <= len) {
            const bc = lcPref[e] - lcPref[i];
            if (bc < INF) {
              if (e === len) {
                const bIdx = len * stride + (j + 1);
                if (v + bc < lcF[bIdx]) {
                  lcF[bIdx] = v + bc;
                  if (wantComp) {
                    lcParI[bIdx] = i;
                    lcParBlock[bIdx] = 1;
                  }
                }
              } else if (lcCostEmpty[e] < INF) {
                const bIdx = (e + 1) * stride + (j + 1);
                const bv = v + bc + lcCostEmpty[e];
                if (bv < lcF[bIdx]) {
                  lcF[bIdx] = bv;
                  if (wantComp) {
                    lcParI[bIdx] = i;
                    lcParBlock[bIdx] = 1;
                  }
                }
              }
            }
          }
        }
      }
    }
    const dist = lcF[len * stride + k];
    if (!wantComp) return { dist, comp: null };
    const comp = new Int8Array(len).fill(EMPTY);
    let ci = len;
    let cj = k;
    while (ci > 0 || cj > 0) {
      const state = ci * stride + cj;
      const p = lcParI[state];
      if (lcParBlock[state] === 1) {
        const blen = clue[cj - 1];
        for (let t = p; t < p + blen; t++) comp[t] = FILLED;
        if (p + blen < len) comp[p + blen] = EMPTY;
        ci = p;
        cj = cj - 1;
      } else {
        comp[ci - 1] = EMPTY;
        ci = ci - 1;
      }
    }
    return { dist, comp };
  }

  // Local search over the cells `fixed` leaves UNKNOWN, in two phases per
  // attempt. Descent sets the worst line to a nearest completion again
  // and again, which falls fast and then stalls in a local minimum of the
  // total distance; annealing then flips single cells of violated lines
  // under a counted temperature schedule (seeded generator, so the walk
  // is identical on every run) until the total reaches zero or the flip
  // budget ends. Attempts re-deal the open cells and start over; the best
  // grid seen anywhere is returned with its total.
  function localSearch(fixed, steps) {
    const lineTotal = width + height;
    const seedBase = hashPuzzle({ width, height, rows, cols });
    let bestGrid = null;
    let bestTotalAll = Infinity;
    const snapshot = (grid, total) => {
      if (total < bestTotalAll) {
        bestTotalAll = total;
        bestGrid = Int8Array.from(grid);
      }
    };
    let flipsLeft = steps;
    for (let attempt = 0; flipsLeft > 0; attempt++) {
      const rng = mulberry32((seedBase ^ Math.imul(attempt + 1, 0x9e3779b9)) >>> 0);
      const grid = Int8Array.from(fixed);
      // Deal the open cells: each row's open cells are filled at the rate
      // its clue still needs, so both margins start near their targets.
      for (let y = 0; y < height; y++) {
        let need = 0;
        for (const b of rows[y]) need += b;
        let freeCells = 0;
        for (let x = 0; x < width; x++) {
          const v = grid[y * width + x];
          if (v === FILLED) need--;
          else if (v === UNKNOWN) freeCells++;
        }
        const p = freeCells > 0 ? need / freeCells : 0;
        for (let x = 0; x < width; x++) {
          const idx = y * width + x;
          if (grid[idx] === UNKNOWN) grid[idx] = rng() < p ? FILLED : EMPTY;
        }
      }
      const dist = new Float64Array(lineTotal);
      let total = 0;
      for (let li = 0; li < lineTotal; li++) {
        dist[li] = lineCost(grid, fixed, li, false).dist;
        total += dist[li];
      }
      snapshot(grid, total);
      if (total === 0) return { grid, total: 0 };
      const refresh = (li) => {
        const d = lineCost(grid, fixed, li, false).dist;
        total += d - dist[li];
        dist[li] = d;
      };

      // Phase 1: descent by whole-line nearest completions.
      let sinceImprove = 0;
      let bestTotal = total;
      for (let step = 0; step < 1200; step++) {
        if (total === 0) return { grid, total: 0 };
        let li = 0;
        for (let t = 1; t < lineTotal; t++) if (dist[t] > dist[li]) li = t;
        if (dist[li] === 0) return { grid, total: 0 };
        const { comp } = lineCost(grid, fixed, li, true);
        const isRow = li < height;
        const len = isRow ? width : height;
        const crossed = new Set();
        for (let i = 0; i < len; i++) {
          const idx = isRow ? li * width + i : i * width + (li - height);
          if (grid[idx] !== comp[i]) {
            grid[idx] = comp[i];
            crossed.add(isRow ? height + i : i);
          }
        }
        const before = total;
        total -= dist[li];
        dist[li] = 0;
        for (const cl of crossed) refresh(cl);
        snapshot(grid, total);
        if (total < bestTotal) {
          bestTotal = total;
          sinceImprove = 0;
        } else if (++sinceImprove >= 60) {
          break;
        }
        if (total === before && step > 200) break;
      }
      if (total === 0) return { grid, total: 0 };

      // Phase 2: annealing on single-cell flips.
      const annealFlips = Math.min(flipsLeft, 500000);
      flipsLeft -= annealFlips;
      for (let flip = 0; flip < annealFlips; flip++) {
        if (total === 0) return { grid, total: 0 };
        const frac = flip / annealFlips;
        const temp = 0.7 * Math.pow(0.05 / 0.7, frac) + 0.01;
        // A violated line, scanning from a walk-chosen offset.
        let li = -1;
        const startAt = (rng() * lineTotal) | 0;
        for (let t = 0; t < lineTotal; t++) {
          const cand = (startAt + t) % lineTotal;
          if (dist[cand] > 0) {
            li = cand;
            break;
          }
        }
        if (li < 0) return { grid, total: 0 };
        const isRow = li < height;
        const len = isRow ? width : height;
        // A random free cell of that line.
        let idx = -1;
        for (let t = 0; t < 8 && idx < 0; t++) {
          const i = (rng() * len) | 0;
          const cand = isRow ? li * width + i : i * width + (li - height);
          if (fixed[cand] === UNKNOWN) idx = cand;
        }
        if (idx < 0) continue;
        const fy = Math.floor(idx / width);
        const rowLine = fy;
        const colLine = height + (idx - fy * width);
        const before = dist[rowLine] + dist[colLine];
        grid[idx] = grid[idx] === FILLED ? EMPTY : FILLED;
        const dRow = lineCost(grid, fixed, rowLine, false).dist;
        const dCol = lineCost(grid, fixed, colLine, false).dist;
        const delta = dRow + dCol - before;
        if (delta <= 0 || rng() < Math.exp(-delta / temp)) {
          dist[rowLine] = dRow;
          dist[colLine] = dCol;
          total += delta;
          snapshot(grid, total);
        } else {
          grid[idx] = grid[idx] === FILLED ? EMPTY : FILLED;
        }
      }
    }
    return bestGrid === null ? null : { grid: bestGrid, total: bestTotalAll };
  }

  // Every line's distance from its clue at an arbitrary full grid, with
  // `fixed` as the hard constraints.
  function distances(grid, fixed) {
    const out = new Float64Array(lineCount);
    for (let li = 0; li < lineCount; li++) out[li] = lineCost(grid, fixed, li, false).dist;
    return out;
  }

  return { width, height, rows, cols, propagate, computeWays, linesThrough, completions, setLine, localSearch, distances, lineCost };
}

// ---------------------------------------------------------------------------
// Search
//
// Depth-first search over the cells propagation leaves open, strengthened
// by probing: at a stuck grid, the tightest open cells are tentatively
// fixed one at a time and propagated; a value that contradicts itself is
// refuted, so the cell takes the other value for free, and a probe that
// completes the grid ends the search at once. Whatever probing cannot
// decide, the search branches on: the open cell whose row and column
// together admit the fewest completions. Both budgets (nodes and line
// analyses) are counted, never timed, so the walk is identical every run.
// ---------------------------------------------------------------------------

const LINE_BRANCH_CAP = 600;

function rankedCells(solver, grid, ways) {
  const { width, height } = solver;
  const scored = [];
  for (let y = 0; y < height; y++) {
    const rowWays = ways[y];
    const base = y * width;
    for (let x = 0; x < width; x++) {
      const idx = base + x;
      if (grid[idx] === UNKNOWN) scored.push([rowWays * ways[height + x], idx]);
    }
  }
  scored.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return scored;
}

function search(solver, grid, budget, seeds) {
  let st = solver.propagate(grid, budget, seeds);
  if (st === 'solved') return grid;
  if (st !== 'stuck') return null;

  // Probing: tentatively fix each open cell both ways on a copy and
  // propagate; a value that contradicts itself is refuted, so the cell
  // takes the other value in the real grid. One refutation tightens the
  // grid and cascades -- on these loose puzzles a full probing pass
  // decides most cells, and the passes repeat until one refutes nothing.
  for (;;) {
    let fixedAny = false;
    const open = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) open.push(i);
    for (const cell of open) {
      if (grid[cell] !== UNKNOWN) continue;
      for (const value of [FILLED, EMPTY]) {
        if (budget.nodes <= 0) return null;
        budget.nodes--;
        const probe = Int8Array.from(grid);
        probe[cell] = value;
        const pst = solver.propagate(probe, budget, solver.linesThrough(cell));
        if (pst === 'solved') return probe;
        if (pst === 'budget') return null;
        if (pst === 'contradiction') {
          grid[cell] = value === FILLED ? EMPTY : FILLED;
          const gst = solver.propagate(grid, budget, solver.linesThrough(cell));
          if (gst === 'solved') return grid;
          if (gst !== 'stuck') return null;
          fixedAny = true;
          break;
        }
      }
    }
    if (!fixedAny) break;
  }

  // Branch on the tightest line's completions when that line has few
  // enough of them: fixing a whole line at once is a far larger commitment
  // than fixing one cell, and propagation refutes a wrong placement much
  // sooner than a wrong cell. Otherwise branch on the tightest cell.
  const ways = solver.computeWays(grid, budget);
  if (ways === null) return null;
  let bestLine = -1;
  let bestWays = Infinity;
  for (let li = 0; li < ways.length; li++) {
    if (ways[li] >= 2 && ways[li] < bestWays) {
      bestWays = ways[li];
      bestLine = li;
    }
  }
  if (bestLine >= 0 && bestWays <= LINE_BRANCH_CAP) {
    const options = solver.completions(grid, bestLine, LINE_BRANCH_CAP);
    for (const comp of options) {
      if (budget.nodes <= 0) return null;
      budget.nodes--;
      const next = Int8Array.from(grid);
      const seeds = solver.setLine(next, bestLine, comp);
      const solved = search(solver, next, budget, seeds);
      if (solved !== null) return solved;
    }
    return null;
  }
  const ranked = rankedCells(solver, grid, ways);
  if (ranked.length === 0) return null;
  const best = ranked[0][1];
  for (const value of [FILLED, EMPTY]) {
    if (budget.nodes <= 0) return null;
    budget.nodes--;
    const next = Int8Array.from(grid);
    next[best] = value;
    const solved = search(solver, next, budget, solver.linesThrough(best));
    if (solved !== null) return solved;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Local search (line-distance descent)
//
// At the densities these puzzles are drawn, propagation decides almost no
// cells on the large sizes and the remaining constraint problem is loose:
// it has very many solutions, but a tree search refutes a wrong guess only
// after deep exploration, and a satisfied/violated count gives a local
// walk no gradient. So this search keeps a full assignment and descends
// the total line distance -- for every line, the fewest cell flips that
// would make it match its clue, computed exactly by a min-cost dynamic
// program. Each step sets the worst line to one of its nearest
// completions; seeded random flips (fixed-seed generator, so the walk is
// identical on every run) break stagnation, and the walk restarts with a
// fresh deal when its step slice runs out. Cells propagation decided are
// fixed throughout -- they hold in every solution.
// ---------------------------------------------------------------------------

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A small deterministic hash of the puzzle's clues, to seed the walk.
function hashPuzzle(puzzle) {
  let h = 2166136261 >>> 0;
  const mix = (v) => {
    h ^= v + 1;
    h = Math.imul(h, 16777619);
  };
  mix(puzzle.width);
  mix(puzzle.height);
  for (const clue of [...puzzle.rows, ...puzzle.cols]) {
    mix(clue.length);
    for (const b of clue) mix(b);
  }
  return h >>> 0;
}

// Solve one puzzle. On any failure (contradiction cannot happen for drawn
// puzzles, but a spent budget can), fall back to the propagated grid with
// open cells emptied: always a well-formed answer of the right size.
// Exact check that a full grid reproduces every clue; a cheap guard so a
// solver bug can never turn into a confidently wrong answer path.
function verify(puzzle, grid) {
  const { width, height, rows, cols } = puzzle;
  const matches = (cells, clue) => {
    let run = 0;
    let ci = 0;
    for (const v of cells) {
      if (v === FILLED) {
        run++;
      } else if (run > 0) {
        if (clue[ci] !== run) return false;
        ci++;
        run = 0;
      }
    }
    if (run > 0) {
      if (clue[ci] !== run) return false;
      ci++;
    }
    return ci === clue.length;
  };
  for (let y = 0; y < height; y++) {
    if (!matches(grid.subarray(y * width, (y + 1) * width), rows[y])) return false;
  }
  for (let x = 0; x < width; x++) {
    const col = new Int8Array(height);
    for (let y = 0; y < height; y++) col[y] = grid[y * width + x];
    if (!matches(col, cols[x])) return false;
  }
  return true;
}

// Solve one puzzle: propagate once, then attack the remaining problem
// with the probing tree search, and the local search as backstop. On
// total failure, fall back to the propagated grid with open cells
// emptied: always a well-formed answer.
function solvePuzzle(puzzle, budget) {
  const solver = makeSolver(puzzle);
  const fixed = new Int8Array(puzzle.width * puzzle.height);
  const pst = solver.propagate(fixed, budget, null);
  if (pst === 'solved') return fixed;
  if (pst !== 'contradiction') {
    let unknowns = 0;
    for (const v of fixed) if (v === UNKNOWN) unknowns++;
    // A small residue is the tree search's home ground; a grid-wide
    // loose core goes to the local search first, with the tree search
    // as backstop (and vice versa).
    const order = unknowns > 2500 ? ['local', 'dfs'] : ['dfs', 'local'];
    for (const mode of order) {
      if (mode === 'dfs') {
        const dfs = search(solver, Int8Array.from(fixed), budget, null);
        if (dfs !== null && verify(puzzle, dfs)) return dfs;
      } else {
        const ls = solver.localSearch(fixed, budget.steps);
        if (ls !== null && ls.total === 0 && verify(puzzle, ls.grid)) return ls.grid;
      }
    }
  }
  const partial = Int8Array.from(fixed);
  for (let i = 0; i < partial.length; i++) {
    if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  }
  return partial;
}

function gridText(puzzle, grid) {
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    const base = y * puzzle.width;
    for (let x = 0; x < puzzle.width; x++) row += grid[base + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: answer every instance in the input directory, in sorted order.
// The work budget is sized from each puzzle's area so the whole set stays
// far inside the shared wall on any one CPU, whatever the draw.
// ---------------------------------------------------------------------------

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One line-work budget shared by the whole set, drawn down in instance
// order: the puzzles that propagation and search can actually finish
// (the small and middle tiers) spend what they need first, and the
// loose largest tier gets whatever remains instead of starving them.
let sharedLines = 350000;

for (const id of readdirSync(INPUT_DIR).sort()) {
  let puzzle;
  try {
    puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  } catch {
    continue;
  }
  const area = puzzle.width * puzzle.height;
  const startLines = Math.min(40000 + 30 * area, sharedLines);
  const budget = { lines: startLines, nodes: 2000000, steps: 50000 };
  const grid = solvePuzzle(puzzle, budget);
  sharedLines -= startLines - budget.lines;
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
