// Nonogram solver: exact line analysis by forward/backward dynamic
// programming, propagation to a fixed point, full probing of open cells,
// depth-first search over the most constrained line or cell, and a
// deterministic local search as the fallback. All budgets are counted in
// line analyses, never read from the clock, and every random choice comes
// from a PRNG seeded by the puzzle itself, so two runs write the same bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const INF_COST = 1e9;

// ---------------------------------------------------------------- PRNG ----

function hashSeed(text) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------- parsing ----

function parsePuzzle(text) {
  const lines = text
    .split('\n')
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  const [w, h] = lines[0].split(/\s+/).map(Number);
  const clue = (s) => {
    const v = s.split(/\s+/).map(Number);
    return v.length === 1 && v[0] === 0 ? [] : v;
  };
  const rowClues = [];
  const colClues = [];
  for (let r = 0; r < h; r++) rowClues.push(clue(lines[1 + r]));
  for (let c = 0; c < w; c++) colClues.push(clue(lines[1 + h + c]));
  return { w, h, rowClues, colClues };
}

// ------------------------------------------------- line DP, shared bits ----

const MAXN = 72;
const MAXK = 40;
const _F = new Uint8Array((MAXN + 1) * MAXK);
const _B = new Uint8Array((MAXN + 1) * MAXK);
const _cnt = new Float64Array((MAXN + 1) * MAXK);
const _prefE = new Int32Array(MAXN + 1);
const _prefF = new Int32Array(MAXN + 1);
const _cF = new Float64Array((MAXN + 1) * MAXK);
const _cB = new Float64Array((MAXN + 1) * MAXK);
const _sumF = new Float64Array(MAXN + 1);
const _sumE = new Float64Array(MAXN + 1);

// Geometry of one block placement: block j of the clue starts at cell i.
// Returns the cell index just past the block (and its separator, when the
// block is not the last), or -1 when the block cannot fit at all.
function blockNext(n, clue, k, i, j) {
  const e = i + clue[j];
  if (e > n) return -1;
  if (j === k - 1) return e;
  return e < n ? e + 1 : -1;
}

// blockNext plus the known-cell checks: no known-empty cell inside the
// block, and the separator cell (when there is one) not known-filled.
function blockOk(cells, n, clue, k, i, j) {
  const nx = blockNext(n, clue, k, i, j);
  if (nx < 0) return -1;
  const e = i + clue[j];
  if (_prefE[e] - _prefE[i] > 0) return -1;
  if (nx === e + 1 && cells[e] === FILLED) return -1;
  return nx;
}

function linePrefixes(cells, n) {
  _prefE[0] = 0;
  _prefF[0] = 0;
  for (let i = 0; i < n; i++) {
    _prefE[i + 1] = _prefE[i] + (cells[i] === EMPTY ? 1 : 0);
    _prefF[i + 1] = _prefF[i] + (cells[i] === FILLED ? 1 : 0);
  }
}

// ------------------------------------------------------- strict line DP ----

// Exact analysis of one line: fills canF/canE with the values each cell can
// still take in some completion consistent with the known cells, and
// returns false when the line has no completion at all.
function analyzeStrict(cells, n, clue, canF, canE) {
  const k = clue.length;
  const S = k + 1;
  const size = (n + 1) * S;
  linePrefixes(cells, n);
  _F.fill(0, 0, size);
  _B.fill(0, 0, size);
  _F[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (!_F[i * S + j]) continue;
      if (i < n && cells[i] !== FILLED) _F[(i + 1) * S + j] = 1;
      if (j < k) {
        const nx = blockOk(cells, n, clue, k, i, j);
        if (nx >= 0) _F[nx * S + j + 1] = 1;
      }
    }
  }
  if (!_F[n * S + k]) return false;
  _B[n * S + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      let ok = false;
      if (i < n && cells[i] !== FILLED && _B[(i + 1) * S + j]) ok = true;
      if (!ok && j < k) {
        const nx = blockOk(cells, n, clue, k, i, j);
        if (nx >= 0 && _B[nx * S + j + 1]) ok = true;
      }
      _B[i * S + j] = ok ? 1 : 0;
    }
  }
  canF.fill(0, 0, n);
  canE.fill(0, 0, n);
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (!_F[i * S + j] || !_B[i * S + j]) continue;
      if (i < n && cells[i] !== FILLED && _B[(i + 1) * S + j]) canE[i] = 1;
      if (j < k) {
        const nx = blockOk(cells, n, clue, k, i, j);
        if (nx >= 0 && _B[nx * S + j + 1]) {
          const e = i + clue[j];
          for (let t = i; t < e; t++) canF[t] = 1;
          if (nx === e + 1) canE[e] = 1;
        }
      }
    }
  }
  return true;
}

// Number of completions of a line, capped: the forward DP with counts.
function countCompletions(cells, n, clue, cap) {
  const k = clue.length;
  const S = k + 1;
  const size = (n + 1) * S;
  linePrefixes(cells, n);
  _cnt.fill(0, 0, size);
  _cnt[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const v = _cnt[i * S + j];
      if (v === 0) continue;
      if (i < n && cells[i] !== FILLED) {
        const t = (i + 1) * S + j;
        _cnt[t] = Math.min(cap, _cnt[t] + v);
      }
      if (j < k) {
        const nx = blockOk(cells, n, clue, k, i, j);
        if (nx >= 0) {
          const t = nx * S + j + 1;
          _cnt[t] = Math.min(cap, _cnt[t] + v);
        }
      }
    }
  }
  return _cnt[n * S + k];
}

// --------------------------------------------------------- soft line DP ----
// The same transition structure with per-cell costs: cF[t] is the price of
// cell t filled, cE[t] the price of it empty. Used by the local search,
// where the price of a value is how many flips it costs in the cross line,
// or INF_COST when a fixed cell forbids it.

function softPrefixes(cF, cE, n) {
  _sumF[0] = 0;
  _sumE[0] = 0;
  for (let t = 0; t < n; t++) {
    _sumF[t + 1] = _sumF[t] + cF[t];
    _sumE[t + 1] = _sumE[t] + cE[t];
  }
}

function blockCost(cF, cE, clue, k, i, j, nx) {
  const e = i + clue[j];
  return _sumF[e] - _sumF[i] + (nx === e + 1 ? cE[e] : 0);
}

function softForward(cF, cE, n, clue) {
  const k = clue.length;
  const S = k + 1;
  const size = (n + 1) * S;
  _cF.fill(INF_COST, 0, size);
  _cF[0] = 0;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const v = _cF[i * S + j];
      if (v >= INF_COST) continue;
      if (i < n) {
        const t = (i + 1) * S + j;
        const nv = v + cE[i];
        if (nv < _cF[t]) _cF[t] = nv;
      }
      if (j < k) {
        const nx = blockNext(n, clue, k, i, j);
        if (nx >= 0) {
          const t = nx * S + j + 1;
          const nv = v + blockCost(cF, cE, clue, k, i, j, nx);
          if (nv < _cF[t]) _cF[t] = nv;
        }
      }
    }
  }
  return _cF[n * S + k];
}

function softBackward(cF, cE, n, clue) {
  const k = clue.length;
  const S = k + 1;
  const size = (n + 1) * S;
  _cB.fill(INF_COST, 0, size);
  _cB[n * S + k] = 0;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      let best = INF_COST;
      if (i < n && _cB[(i + 1) * S + j] < INF_COST) {
        best = Math.min(best, cE[i] + _cB[(i + 1) * S + j]);
      }
      if (j < k) {
        const nx = blockNext(n, clue, k, i, j);
        if (nx >= 0 && _cB[nx * S + j + 1] < INF_COST) {
          best = Math.min(
            best,
            blockCost(cF, cE, clue, k, i, j, nx) + _cB[nx * S + j + 1],
          );
        }
      }
      _cB[i * S + j] = best;
    }
  }
  return _cB[0];
}

// Cheapest completion of a line under the given cell costs, with one
// cheapest pattern. Costs are small integers or INF_COST, so the forward
// table compares exactly when the pattern is walked back.
function bestPattern(cF, cE, n, clue) {
  const k = clue.length;
  const S = k + 1;
  softPrefixes(cF, cE, n);
  const total = softForward(cF, cE, n, clue);
  const pattern = new Int8Array(n);
  let i = n;
  let j = k;
  while (i > 0 || j > 0) {
    let moved = false;
    if (j > 0) {
      const L = clue[j - 1];
      const s = j < k ? i - L - 1 : i - L;
      if (s >= 0) {
        const nx = blockNext(n, clue, k, s, j - 1);
        if (
          nx === i &&
          _cF[s * S + j - 1] < INF_COST &&
          _cF[s * S + j - 1] + blockCost(cF, cE, clue, k, s, j - 1, nx) ===
            _cF[i * S + j]
        ) {
          for (let t = s; t < s + L; t++) pattern[t] = FILLED;
          if (nx === s + L + 1) pattern[s + L] = EMPTY;
          i = s;
          j = j - 1;
          moved = true;
        }
      }
    }
    if (!moved && i > 0) {
      // The only other way in is an empty step from (i - 1, j), taken only
      // when it is cost-consistent; if neither predecessor matches, the
      // line has no cheapest pattern to walk and the walk stops here
      // rather than wandering off the table.
      if (
        _cF[(i - 1) * S + j] < INF_COST &&
        _cF[(i - 1) * S + j] + cE[i - 1] === _cF[i * S + j]
      ) {
        pattern[i - 1] = EMPTY;
        i = i - 1;
        moved = true;
      }
    }
    if (!moved) break;
  }
  return { cost: total, pattern };
}

// Minimum number of flips that makes a line match its clue.
const _distF = new Float64Array(MAXN);
const _distE = new Float64Array(MAXN);

function lineDistance(cells, n, clue) {
  for (let t = 0; t < n; t++) {
    _distF[t] = cells[t] === FILLED ? 0 : cells[t] === EMPTY ? 1 : 0;
    _distE[t] = cells[t] === EMPTY ? 0 : cells[t] === FILLED ? 1 : 0;
  }
  softPrefixes(_distF, _distE, n);
  return softForward(_distF, _distE, n, clue);
}

// For every cell, the cheapest full-line cost when the cell takes each
// value: outF[t] with t filled, outE[t] with t empty.
function forcedCosts(cF, cE, n, clue, outF, outE) {
  const k = clue.length;
  const S = k + 1;
  softPrefixes(cF, cE, n);
  softForward(cF, cE, n, clue);
  softBackward(cF, cE, n, clue);
  outF.fill(INF_COST, 0, n);
  outE.fill(INF_COST, 0, n);
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const fv = _cF[i * S + j];
      if (fv >= INF_COST) continue;
      if (i < n && _cB[(i + 1) * S + j] < INF_COST) {
        const cand = fv + cE[i] + _cB[(i + 1) * S + j];
        if (cand < outE[i]) outE[i] = cand;
      }
      if (j < k) {
        const nx = blockNext(n, clue, k, i, j);
        if (nx >= 0 && _cB[nx * S + j + 1] < INF_COST) {
          const e = i + clue[j];
          const cand = fv + blockCost(cF, cE, clue, k, i, j, nx) + _cB[nx * S + j + 1];
          for (let t = i; t < e; t++) if (cand < outF[t]) outF[t] = cand;
          if (nx === e + 1 && cand < outE[e]) outE[e] = cand;
        }
      }
    }
  }
}

// -------------------------------------------------- propagation engine ----
// Lines are numbered 0..h-1 for rows and h..h+w-1 for columns. Work is
// counted in line analyses: each one spends 1 from this puzzle's cap and
// from the set-wide pool the caller passes in.

class Solver {
  constructor(puzzle, pool) {
    this.w = puzzle.w;
    this.h = puzzle.h;
    this.rowClues = puzzle.rowClues;
    this.colClues = puzzle.colClues;
    this.pool = pool;
    this.used = 0;
    this.cap = 40000 + 30 * this.w * this.h;
    this.lineBuf = new Int8Array(MAXN);
    this.canF = new Uint8Array(MAXN);
    this.canE = new Uint8Array(MAXN);
  }

  budgetLeft() {
    return Math.min(this.cap - this.used, this.pool.left);
  }

  spend() {
    this.used++;
    this.pool.left--;
  }

  clueOf(line) {
    return line < this.h ? this.rowClues[line] : this.colClues[line - this.h];
  }

  lineLength(line) {
    return line < this.h ? this.w : this.h;
  }

  loadLine(grid, line) {
    if (line < this.h) {
      const base = line * this.w;
      for (let t = 0; t < this.w; t++) this.lineBuf[t] = grid[base + t];
    } else {
      const c = line - this.h;
      for (let t = 0; t < this.h; t++) this.lineBuf[t] = grid[t * this.w + c];
    }
  }

  cellIndex(line, t) {
    return line < this.h ? line * this.w + t : t * this.w + (line - this.h);
  }

  crossLine(line, idx) {
    return line < this.h ? this.h + (idx % this.w) : (idx / this.w) | 0;
  }

  // Analyze one line of the grid and write back every forced cell.
  // Returns { contra, changed } with changed the list of cell indices set.
  applyLine(grid, line) {
    const n = this.lineLength(line);
    const clue = this.clueOf(line);
    this.loadLine(grid, line);
    this.spend();
    const ok = analyzeStrict(this.lineBuf, n, clue, this.canF, this.canE);
    if (!ok) return { contra: true, changed: null };
    let changed = null;
    for (let t = 0; t < n; t++) {
      const idx = this.cellIndex(line, t);
      if (grid[idx] !== UNKNOWN) continue;
      if (!this.canF[t]) {
        grid[idx] = EMPTY;
        (changed ??= []).push(idx);
      } else if (!this.canE[t]) {
        grid[idx] = FILLED;
        (changed ??= []).push(idx);
      }
    }
    return { contra: false, changed };
  }

  // Propagate from the seeded lines to a fixed point. Returns 'contra' on
  // a contradiction, 'done' at the fixed point, or 'stuck' when the work
  // budget ran out mid-way (the deductions made so far are still sound).
  propagate(grid, seeds) {
    const inQ = new Uint8Array(this.h + this.w);
    const queue = [];
    let qh = 0;
    const push = (line) => {
      if (!inQ[line]) {
        inQ[line] = 1;
        queue.push(line);
      }
    };
    for (const s of seeds) push(s);
    while (qh < queue.length) {
      const line = queue[qh++];
      inQ[line] = 0;
      if (this.budgetLeft() <= 0) return 'stuck';
      const { contra, changed } = this.applyLine(grid, line);
      if (contra) return 'contra';
      if (changed) {
        for (const idx of changed) push(this.crossLine(line, idx));
      }
    }
    return 'done';
  }

  allLines() {
    const a = [];
    for (let i = 0; i < this.h + this.w; i++) a.push(i);
    return a;
  }

  countLine(grid, line, cap) {
    this.loadLine(grid, line);
    this.spend();
    return countCompletions(
      this.lineBuf,
      this.lineLength(line),
      this.clueOf(line),
      cap,
    );
  }
}

function statusOf(grid) {
  for (const v of grid) if (v === UNKNOWN) return 'stuck';
  return 'solved';
}

// ------------------------------------------------------------- probing ----
// Full probing: every open cell is tried both ways on a copy of the grid.
// A value whose copy contradicts is ruled out in the real grid, and a cell
// that lands on the same value under both tries is fixed as well. Rounds
// repeat until a round changes nothing or the spend limit is reached.

function probe(solver, grid, spendLimit) {
  const { w, h } = solver;
  while (true) {
    let anyChange = false;
    for (let idx = 0; idx < w * h; idx++) {
      if (grid[idx] !== UNKNOWN) continue;
      if (solver.used >= spendLimit || solver.budgetLeft() <= 0) {
        return statusOf(grid);
      }
      const r = (idx / w) | 0;
      const c = idx % w;
      const g1 = grid.slice();
      g1[idx] = FILLED;
      const st1 = solver.propagate(g1, [r, h + c]);
      if (st1 === 'contra') {
        grid[idx] = EMPTY;
        anyChange = true;
        if (solver.propagate(grid, [r, h + c]) === 'contra') return 'contra';
        continue;
      }
      const g2 = grid.slice();
      g2[idx] = EMPTY;
      const st2 = solver.propagate(g2, [r, h + c]);
      if (st2 === 'contra') {
        grid.set(g1);
        anyChange = true;
        continue;
      }
      let mergedSeeds = null;
      for (let t = 0; t < w * h; t++) {
        if (grid[t] === UNKNOWN && g1[t] !== UNKNOWN && g1[t] === g2[t]) {
          grid[t] = g1[t];
          anyChange = true;
          (mergedSeeds ??= []).push((t / w) | 0, h + (t % w));
        }
      }
      if (mergedSeeds) {
        if (solver.propagate(grid, mergedSeeds) === 'contra') return 'contra';
      }
    }
    if (!anyChange) break;
  }
  return statusOf(grid);
}

// ----------------------------------------------------------------- DFS ----

const _enumCanF = new Uint8Array(MAXN);
const _enumCanE = new Uint8Array(MAXN);

// Up to `limit` completions of one line, in a fixed order (blocks before
// gaps). analyzeStrict leaves the backward table and the known-cell
// prefixes in the shared scratch, and the walk below reads only those, so
// the list is fully materialized before anything else runs a line DP.
function enumerateCompletions(cells, n, clue, limit) {
  const out = [];
  if (!analyzeStrict(cells, n, clue, _enumCanF, _enumCanE)) return out;
  const k = clue.length;
  const S = k + 1;
  const acc = new Int8Array(n);
  const walk = (i, j) => {
    if (out.length >= limit) return;
    if (i === n) {
      if (j === k) out.push(acc.slice());
      return;
    }
    if (j < k) {
      const nx = blockOk(cells, n, clue, k, i, j);
      if (nx >= 0 && _B[nx * S + j + 1]) {
        const e = i + clue[j];
        for (let t = i; t < e; t++) acc[t] = FILLED;
        if (nx === e + 1) acc[e] = EMPTY;
        walk(nx, j + 1);
        if (out.length >= limit) return;
      }
    }
    if (i < n && cells[i] !== FILLED && _B[(i + 1) * S + j]) {
      acc[i] = EMPTY;
      walk(i + 1, j);
    }
  };
  walk(0, 0);
  return out;
}

// Depth-first search. The grid arrives propagated and consistent; every
// branch restores it before the next try, so a failed search leaves the
// grid exactly as it was handed in. Branching prefers the line with the
// fewest completions when that count is small enough to enumerate whole,
// and otherwise the open cell whose row and column counts multiply lowest.
function dfs(solver, grid, depth) {
  if (solver.budgetLeft() <= 0) return false;
  const { w, h } = solver;
  // Shallow nodes probe as well as propagate: a probed node closes whole
  // subtrees that propagation alone would have to branch through.
  if (depth <= 2) {
    const allowance = Math.min(1200, Math.floor(solver.budgetLeft() * 0.25));
    if (allowance > 0) {
      const pst = probe(solver, grid, solver.used + allowance);
      if (pst === 'contra') return false;
      if (pst === 'solved') return true;
    }
  }
  const totalLines = h + w;
  const counts = new Float64Array(totalLines);
  let bestLine = -1;
  let bestCount = Infinity;
  for (let line = 0; line < totalLines; line++) {
    const cnt = solver.countLine(grid, line, 4096);
    counts[line] = cnt;
    if (cnt >= 2 && cnt < bestCount) {
      bestCount = cnt;
      bestLine = line;
    }
  }
  if (bestLine >= 0 && bestCount <= 24) {
    const n = solver.lineLength(bestLine);
    solver.loadLine(grid, bestLine);
    const cellsCopy = solver.lineBuf.slice(0, n);
    const options = enumerateCompletions(
      cellsCopy,
      n,
      solver.clueOf(bestLine),
      24,
    );
    const seeds = [bestLine];
    for (let line = 0; line < totalLines; line++) {
      if (line !== bestLine && (line < h) !== (bestLine < h)) seeds.push(line);
    }
    for (const opt of options) {
      const save = grid.slice();
      for (let t = 0; t < n; t++) {
        const idx = solver.cellIndex(bestLine, t);
        if (grid[idx] === UNKNOWN) grid[idx] = opt[t];
      }
      const st = solver.propagate(grid, seeds);
      if (st !== 'contra') {
        if (statusOf(grid) === 'solved') return true;
        if (dfs(solver, grid, depth + 1)) return true;
      }
      grid.set(save);
      if (solver.budgetLeft() <= 0) return false;
    }
    return false;
  }
  let bestIdx = -1;
  let bestProd = Infinity;
  for (let idx = 0; idx < w * h; idx++) {
    if (grid[idx] !== UNKNOWN) continue;
    const r = (idx / w) | 0;
    const c = idx % w;
    const prod = counts[r] * counts[h + c];
    if (prod < bestProd) {
      bestProd = prod;
      bestIdx = idx;
    }
  }
  if (bestIdx < 0) return false;
  const r = (bestIdx / w) | 0;
  const c = bestIdx % w;
  for (const v of [FILLED, EMPTY]) {
    const save = grid.slice();
    grid[bestIdx] = v;
    const st = solver.propagate(grid, [r, h + c]);
    if (st !== 'contra') {
      if (statusOf(grid) === 'solved') return true;
      if (dfs(solver, grid, depth + 1)) return true;
    }
    grid.set(save);
    if (solver.budgetLeft() <= 0) return false;
  }
  return false;
}

// -------------------------------------------------------- local search ----
// Fallback for a puzzle the search could not finish. The cost of a grid is
// the sum over all lines of the min-flip distance to its clue. The start
// grid completes every row exactly while respecting the fixed cells the
// exact phases settled. Whole-line descent then re-picks each line as the
// cheapest pattern under the cross lines' forced costs, and a seeded
// annealing walk of single-cell flips takes over when descent stalls.

function optimizeLine(solver, cur, fixed, isRow, idx) {
  const { w, h } = solver;
  const n = isRow ? w : h;
  const cn = isRow ? h : w;
  const clue = isRow ? solver.rowClues[idx] : solver.colClues[idx];
  const lcF = new Float64Array(n);
  const lcE = new Float64Array(n);
  const cross = new Int8Array(cn);
  const ccF = new Float64Array(cn);
  const ccE = new Float64Array(cn);
  const oF = new Float64Array(cn);
  const oE = new Float64Array(cn);
  for (let t = 0; t < n; t++) {
    for (let s = 0; s < cn; s++) {
      cross[s] = isRow ? cur[s * w + t] : cur[t * w + idx];
      const f = isRow ? fixed[s * w + t] : fixed[t * w + idx];
      ccF[s] = cross[s] === FILLED ? 0 : cross[s] === EMPTY ? 1 : 0;
      ccE[s] = cross[s] === EMPTY ? 0 : cross[s] === FILLED ? 1 : 0;
      if (f === EMPTY) ccF[s] = INF_COST;
      else if (f === FILLED) ccE[s] = INF_COST;
    }
    const crossClue = isRow ? solver.colClues[t] : solver.rowClues[t];
    forcedCosts(ccF, ccE, cn, crossClue, oF, oE);
    lcF[t] = oF[idx];
    lcE[t] = oE[idx];
    const own = isRow ? fixed[idx * w + t] : fixed[t * w + idx];
    if (own === EMPTY) lcF[t] = INF_COST;
    else if (own === FILLED) lcE[t] = INF_COST;
  }
  const { cost, pattern } = bestPattern(lcF, lcE, n, clue);
  if (cost >= INF_COST) return false;
  let changed = false;
  for (let t = 0; t < n; t++) {
    const idxCell = isRow ? idx * w + t : t * w + idx;
    if (cur[idxCell] !== pattern[t]) {
      cur[idxCell] = pattern[t];
      changed = true;
    }
  }
  return changed;
}

function localSearch(solver, fixed, rng) {
  const { w, h } = solver;
  const cur = new Int8Array(w * h);
  const cF = new Float64Array(MAXN);
  const cE = new Float64Array(MAXN);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const f = fixed[r * w + c];
      cF[c] = f === EMPTY ? INF_COST : 0;
      cE[c] = f === FILLED ? INF_COST : 0;
    }
    const { cost, pattern } = bestPattern(cF, cE, w, solver.rowClues[r]);
    for (let c = 0; c < w; c++) {
      cur[r * w + c] =
        cost >= INF_COST && pattern[c] === UNKNOWN ? EMPTY : pattern[c];
    }
  }
  const lineCells = new Int8Array(MAXN);
  const rowDist = (r) => {
    for (let c = 0; c < w; c++) lineCells[c] = cur[r * w + c];
    return lineDistance(lineCells, w, solver.rowClues[r]);
  };
  const colDist = (c) => {
    for (let r = 0; r < h; r++) lineCells[r] = cur[r * w + c];
    return lineDistance(lineCells, h, solver.colClues[c]);
  };
  let total = 0;
  for (let r = 0; r < h; r++) total += rowDist(r);
  for (let c = 0; c < w; c++) total += colDist(c);
  if (total === 0) return cur;
  for (let sweep = 0; sweep < 6 && total > 0; sweep++) {
    const before = total;
    for (let r = 0; r < h; r++) optimizeLine(solver, cur, fixed, true, r);
    for (let c = 0; c < w; c++) optimizeLine(solver, cur, fixed, false, c);
    total = 0;
    for (let r = 0; r < h; r++) total += rowDist(r);
    for (let c = 0; c < w; c++) total += colDist(c);
    if (total >= before) break;
  }
  const maxSteps = Math.min(6000, 1500 + w * h);
  let steps = 0;
  while (total > 0 && steps < maxSteps) {
    steps++;
    const idx = (rng() * w * h) | 0;
    if (fixed[idx] !== UNKNOWN) continue;
    const r = (idx / w) | 0;
    const c = idx % w;
    const before = rowDist(r) + colDist(c);
    cur[idx] = cur[idx] === FILLED ? EMPTY : FILLED;
    const delta = rowDist(r) + colDist(c) - before;
    const temp = 1.5 * (1 - steps / maxSteps) + 0.05;
    if (delta <= 0 || rng() < Math.exp(-delta / temp)) {
      total += delta;
    } else {
      cur[idx] = cur[idx] === FILLED ? EMPTY : FILLED;
    }
  }
  return cur;
}

// --------------------------------------------------------- one instance ----

function solveInstance(puzzle, pool) {
  const solver = new Solver(puzzle, pool);
  const grid = new Int8Array(solver.w * solver.h);
  solver.propagate(grid, solver.allLines());
  if (statusOf(grid) !== 'solved' && solver.budgetLeft() > 0) {
    const spendLimit = solver.used + Math.floor(solver.budgetLeft() * 0.8);
    probe(solver, grid, spendLimit);
  }
  if (statusOf(grid) !== 'solved') {
    dfs(solver, grid, 0);
  }
  if (statusOf(grid) === 'solved') return grid;
  const rng = mulberry32(
    hashSeed(JSON.stringify([puzzle.rowClues, puzzle.colClues])),
  );
  return localSearch(solver, grid, rng);
}

// ----------------------------------------------------------------- main ----

function gridText(puzzle, grid) {
  const rows = [];
  for (let r = 0; r < puzzle.h; r++) {
    let line = '';
    for (let c = 0; c < puzzle.w; c++) {
      line += grid[r * puzzle.w + c] === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One work pool shared by the whole set, drawn in instance order.
const pool = { left: 350000 };
for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const grid = solveInstance(puzzle, pool);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
