// Nonogram solver: exact line solving by DP, propagation to a fixed point,
// full probing, then depth-first search with propagation. Deterministic:
// work is budgeted by counting line solves, never by the wall clock, so two
// runs produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget in line solves, per puzzle, scaled by puzzle area so the whole
// set stays well inside the 60 s wall. Counted deterministically.
const BUDGET_PER_CELL = 30;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Exact line solver. `line` holds UNKNOWN/FILLED/EMPTY, `clue` the block
// lengths. Writes the forced value of every cell into `out` (UNKNOWN where
// both values are possible). Returns false when no placement fits.
// Scratch buffers are reused across calls (single-threaded, no allocation
// in the hot loop).
// ---------------------------------------------------------------------------
class LineSolver {
  constructor(maxLen, maxBlocks) {
    this.emptyPref = new Int32Array(maxLen + 1);
    this.filledPref = new Int32Array(maxLen + 1);
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
  }

  solve(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const { emptyPref, filledPref, fwd, bwd, canEmpty, fillMark } = this;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const W1 = L + 1;
    const W2 = L + 2;
    // Zero the regions this call uses: bwd entries at [L] and [L+1] are read
    // but never written by the DP below, so stale values from an earlier
    // call with a different line length would corrupt the result.
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
    // fwd[j*(L+1)+i]: blocks 0..j-1 fit in [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = filledPref[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j*(L+2)+i]: blocks j..k-1 fit in [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && emptyPref[e] - emptyPref[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    for (let c = 0; c < L; c++) canEmpty[c] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
        const e = s + len;
        let left;
        if (j === 0) left = fwd[s] === 1;
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        let right;
        if (j === k - 1) right = bwd[k * W2 + e] === 1;
        else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (line[c] === FILLED) {
        out[c] = FILLED;
        continue;
      }
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Puzzle solver: propagation, probing, DFS.
// ---------------------------------------------------------------------------
class PuzzleSolver {
  constructor(puzzle) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    const maxLen = Math.max(this.W, this.H);
    let maxBlocks = 0;
    for (const c of puzzle.rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of puzzle.cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.ls = new LineSolver(maxLen, maxBlocks);
    this.work = 0; // line solves spent
    this.budget = Math.max(120000, Math.floor(this.W * this.H * BUDGET_PER_CELL));
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.rowDirty = new Uint8Array(this.H);
    this.colDirty = new Uint8Array(this.W);
  }

  // Propagate to a fixed point on `grid` (modified in place). Returns
  // 'solved' | 'stuck' | 'contradiction' | 'budget'. dirty arrays are
  // scratch; pass null to start from all lines dirty.
  propagate(grid, dirtyRows, dirtyCols) {
    const { p, W, H, ls } = this;
    // Copy the caller's dirty flags into the instance scratch arrays
    // (never alias them: clearing the working array must not clear the
    // caller's flags).
    const rowDirty = this.rowDirty;
    const colDirty = this.colDirty;
    if (dirtyRows) rowDirty.set(dirtyRows);
    else rowDirty.fill(1);
    if (dirtyCols) colDirty.set(dirtyCols);
    else colDirty.fill(1);
    for (;;) {
      let more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'budget';
        if (!ls.solve(this.rowBuf, p.rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'budget';
        if (!ls.solve(this.colBuf, p.cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
      if (!more) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  // A full grid satisfies every clue (full lines are skipped by the
  // propagation loop, so they must be checked here).
  verify(grid) {
    const { p, W, H } = this;
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      const blocks = [];
      let run = 0;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === FILLED) run++;
        else if (run > 0) {
          blocks.push(run);
          run = 0;
        }
      }
      if (run > 0) blocks.push(run);
      if (!same(blocks, p.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const blocks = [];
      let run = 0;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === FILLED) run++;
        else if (run > 0) {
          blocks.push(run);
          run = 0;
        }
      }
      if (run > 0) blocks.push(run);
      if (!same(blocks, p.cols[x])) return false;
    }
    return true;
  }

  // One trial: set `cell` to `value` on a copy and propagate only the
  // affected row/column to start. Returns {grid, status}.
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    const status = this.propagate(g, dr, dc);
    return { grid: g, status };
  }

  // Full probing: every unknown cell tried both ways. A value that
  // contradicts is ruled out (the other trial's grid is adopted wholesale);
  // cells both trials agree on are set. Repeats until a full pass moves
  // nothing. Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  probe(grid) {
    let status = this.propagate(grid, null, null);
    if (status !== 'stuck') return status;
    for (;;) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > this.budget) return 'budget';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'budget' || b.status === 'budget') return 'budget';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            status = this.propagate(grid, null, null);
            if (status !== 'stuck') return status;
          }
        }
        if (changed) moved = true;
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  // Choose a branch cell: the first unknown cell of the row or column with
  // the fewest unknown cells (most constrained line).
  pickBranch(grid) {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          if (first < 0) first = y * W + x;
          n++;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
        if (n === 1) return best;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          if (first < 0) first = y * W + x;
          n++;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
        if (n === 1) return best;
      }
    }
    return best;
  }

  // DFS with full probing at every node (line solving alone is too weak
  // on these random puzzles; probing prunes the tree decisively).
  // Returns a solved grid, or null.
  search(grid, depth) {
    const status = this.probe(grid);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    const cell = this.pickBranch(grid);
    if (cell < 0) return null;
    // Try FILLED first, then EMPTY (deterministic order).
    for (const value of [FILLED, EMPTY]) {
      if (this.work > this.budget) return null;
      const g = grid.slice();
      g[cell] = value;
      const r = this.search(g, depth + 1);
      if (r) return r;
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    const solved = this.search(grid, 0);
    return solved ?? grid; // unsolved: best-effort grid, unknowns written '.'
  }
}

function gridText(puzzle, grid) {
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let s = '';
    for (let x = 0; x < puzzle.width; x++) {
      s += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new PuzzleSolver(puzzle);
  const grid = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
