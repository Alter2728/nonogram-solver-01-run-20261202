// Nonogram solver: exact line deduction (forward/backward DP) with queue
// propagation and probing, plus belief-propagation decimation for large
// puzzles, finished by depth-first search. Budgets are work counts only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, F = 1, E = 2, NEG = -1e100;
function lse(a, b) { if (a === NEG) return b; if (b === NEG) return a; const m = Math.max(a, b); return m + Math.log(Math.exp(a - m) + Math.exp(b - m)); }
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}
function solve(p) {
  const W = p.w, H = p.h, N = W * H, ML = Math.max(W, H);
  const MK = Math.max(1, ...p.rows.map((c) => c.length), ...p.cols.map((c) => c.length));
  const eB = new Int32Array(ML + 1), fB = new Int32Array(ML + 1);
  const fwd = new Uint8Array((MK + 1) * (ML + 1)), bwd = new Uint8Array((MK + 1) * (ML + 2));
  const canE = new Uint8Array(ML), mark = new Int32Array(ML + 1);
  const fc = new Float64Array((MK + 1) * (ML + 1)), bc = new Float64Array((MK + 1) * (ML + 2));
  const markF = new Float64Array(ML + 1);
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W), colBuf = new Int8Array(H), colOut = new Int8Array(H);
  const fillC = new Float64Array(ML);
  let work = 0, nodes = 0, nodeCap = 0, solution = null;
  const workCap = N > 2500 ? 70000 : N > 1200 ? 120000 : 30000;
  function solveLine(line, clue, out) {
    const L = line.length, k = clue.length;
    for (let i = 0; i < L; i++) { eB[i + 1] = eB[i] + (line[i] === E ? 1 : 0); fB[i + 1] = fB[i] + (line[i] === F ? 1 : 0); }
    const W1 = L + 1; fwd.fill(0, 0, (k + 1) * W1);
    for (let i = 0; i <= L; i++) fwd[i] = fB[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) { const len = clue[j - 1];
      for (let i = 1; i <= L; i++) { let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== F; const s = i - len;
        if (!ok && s >= 0 && eB[i] - eB[s] === 0) { if (j === 1) ok = fwd[s] === 1; else ok = s >= 1 && line[s - 1] !== F && fwd[(j - 1) * W1 + s - 1] === 1; }
        fwd[j * W1 + i] = ok ? 1 : 0; } }
    if (fwd[k * W1 + L] !== 1) return false;
    const W2 = L + 2; bwd.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fB[L] - fB[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) { const len = clue[j];
      for (let i = L - 1; i >= 0; i--) { let ok = line[i] !== F && bwd[j * W2 + i + 1] === 1; const e = i + len;
        if (!ok && e <= L && eB[e] - eB[i] === 0) { if (j === k - 1) ok = bwd[k * W2 + e] === 1; else ok = e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1; }
        bwd[j * W2 + i] = ok ? 1 : 0; } }
    for (let c = 0; c < L; c++) { canE[c] = 0; if (line[c] === F) continue; for (let j = 0; j <= k; j++) if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; } }
    mark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) { const len = clue[j];
      for (let s = 0; s + len <= L; s++) { if (eB[s + len] - eB[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1; if (!left) continue;
        const e = s + len; const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1; if (!right) continue;
        mark[s]++; mark[e]--; } }
    let run = 0;
    for (let c = 0; c < L; c++) { run += mark[c]; const f = run > 0, e = canE[c] === 1; if (!f && !e) return false; out[c] = f && e ? U : f ? F : E; }
    return true;
  }
  function countLine(line, clue, cap, fillCounts) {
    const L = line.length, k = clue.length;
    for (let i = 0; i < L; i++) { eB[i + 1] = eB[i] + (line[i] === E ? 1 : 0); fB[i + 1] = fB[i] + (line[i] === F ? 1 : 0); }
    const W1 = L + 1; fc.fill(0, 0, (k + 1) * W1);
    for (let i = 0; i <= L; i++) fc[i] = fB[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) { const len = clue[j - 1];
      for (let i = 1; i <= L; i++) { let v = 0; if (line[i - 1] !== F) v += fc[j * W1 + i - 1]; const s = i - len;
        if (s >= 0 && eB[i] - eB[s] === 0) { if (j === 1) v += fc[s]; else if (s >= 1 && line[s - 1] !== F) v += fc[(j - 1) * W1 + s - 1]; }
        fc[j * W1 + i] = Math.min(cap, v); } }
    const total = fc[k * W1 + L];
    if (fillCounts) {
      const W2 = L + 2; bc.fill(0, 0, (k + 1) * W2);
      for (let i = 0; i <= L; i++) bc[k * W2 + i] = fB[L] - fB[i] === 0 ? 1 : 0;
      for (let j = k - 1; j >= 0; j--) { const len = clue[j];
        for (let i = L - 1; i >= 0; i--) { let v = 0; if (line[i] !== F) v += bc[j * W2 + i + 1]; const e = i + len;
          if (e <= L && eB[e] - eB[i] === 0) { if (j === k - 1) v += bc[k * W2 + e]; else if (e < L && line[e] !== F) v += bc[(j + 1) * W2 + e + 1]; }
          bc[j * W2 + i] = Math.min(cap, v); } }
      fillCounts.fill(0, 0, L); markF.fill(0, 0, L + 1);
      for (let j = 0; j < k; j++) { const len = clue[j];
        for (let s = 0; s + len <= L; s++) { if (eB[s + len] - eB[s] !== 0) continue;
          const left = j === 0 ? fc[s] : s >= 1 && line[s - 1] !== F ? fc[j * W1 + s - 1] : 0; if (left === 0) continue;
          const e = s + len; const right = j === k - 1 ? bc[k * W2 + e] : e < L && line[e] !== F ? bc[(j + 1) * W2 + e + 1] : 0; if (right === 0) continue;
          const add = Math.min(cap, left * right); markF[s] += add; markF[e] -= add; } }
      let run = 0; for (let c = 0; c < L; c++) { run += markF[c]; fillCounts[c] = Math.min(cap, run); }
    }
    return total;
  }
  function propagate(grid, dR, dC) {
    let more = true;
    while (more) { more = false;
      for (let y = 0; y < H; y++) { if (!dR[y]) continue; dR[y] = 0;
        let unk = 0; for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === U) unk++; }
        if (unk === 0) continue; work++;
        if (!solveLine(rowBuf, p.rows[y], rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; dC[x] = 1; more = true; } }
      for (let x = 0; x < W; x++) { if (!dC[x]) continue; dC[x] = 0;
        let unk = 0; for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === U) unk++; }
        if (unk === 0) continue; work++;
        if (!solveLine(colBuf, p.cols[x], colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; dR[y] = 1; more = true; } } }
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
    return 'solved';
  }
  function verify(grid) {
    for (let y = 0; y < H; y++) { const c = []; let run = 0; for (let x = 0; x < W; x++) { if (grid[y * W + x] === F) run++; else if (run) { c.push(run); run = 0; } } if (run) c.push(run); if (c.length !== p.rows[y].length || !c.every((v, i) => v === p.rows[y][i])) return false; }
    for (let x = 0; x < W; x++) { const c = []; let run = 0; for (let y = 0; y < H; y++) { if (grid[y * W + x] === F) run++; else if (run) { c.push(run); run = 0; } } if (run) c.push(run); if (c.length !== p.cols[x].length || !c.every((v, i) => v === p.cols[x][i])) return false; }
    return true;
  }
  function trial(grid, cell, v) { const g = grid.slice(); g[cell] = v; const dr = new Uint8Array(H), dc = new Uint8Array(W); dr[(cell / W) | 0] = 1; dc[cell % W] = 1; return { g, st: propagate(g, dr, dc) }; }
  function probe(grid, cap) {
    let st = propagate(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
    if (st !== 'stuck') return st;
    let moved = true;
    while (moved) { moved = false;
      for (let cell = 0; cell < grid.length; cell++) { if (grid[cell] !== U) continue; if (work > cap) return 'stuck';
        const a = trial(grid, cell, F); if (a.st === 'solved') { grid.set(a.g); return 'solved'; }
        const b = trial(grid, cell, E); if (b.st === 'solved' && a.st === 'contradiction') { grid.set(b.g); return 'solved'; }
        if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.st === 'contradiction') { grid.set(b.g); changed = true; }
        else if (b.st === 'contradiction') { grid.set(a.g); changed = true; }
        else { for (let i = 0; i < grid.length; i++) if (grid[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) { grid[i] = a.g[i]; changed = true; }
          if (changed) { st = propagate(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1)); if (st !== 'stuck') return st; } }
        if (changed) moved = true; } }
    return 'stuck';
  }
  const hard = new Int8Array(N).fill(-1);
  const rowMsg = new Float64Array(N), colMsg = new Float64Array(N), tot = new Float64Array(N);
  const Lbuf = new Float64Array(ML), hd = new Int8Array(ML);
  const lw1 = new Float64Array(ML), lw0 = new Float64Array(ML), pr1 = new Float64Array(ML + 1), pr0 = new Float64Array(ML + 1);
  const Fd = new Float64Array((MK + 1) * (ML + 1)), Bd = new Float64Array((MK + 1) * (ML + 2)), logW1 = new Float64Array(ML), post = new Float64Array(ML);
  function softLine(L, h, clue) {
    const n = L.length, k = clue.length;
    for (let i = 0; i < n; i++) { if (h[i] === 1) { lw1[i] = 0; lw0[i] = NEG; } else if (h[i] === 0) { lw1[i] = NEG; lw0[i] = 0; } else { lw1[i] = L[i]; lw0[i] = 0; } }
    for (let i = 0; i < n; i++) { pr1[i + 1] = pr1[i] + lw1[i]; pr0[i + 1] = pr0[i] + lw0[i]; }
    const W1 = n + 1; Fd.fill(NEG, 0, (k + 1) * W1);
    for (let i = 0; i <= n; i++) Fd[i] = pr0[i];
    for (let j = 1; j <= k; j++) { const len = clue[j - 1];
      for (let i = 0; i <= n; i++) { let v = NEG;
        if (i > 0 && Fd[j * W1 + i - 1] > NEG / 2 && lw0[i - 1] > NEG / 2) v = lse(v, Fd[j * W1 + i - 1] + lw0[i - 1]);
        const s = i - len;
        if (s >= 0) { const bcv = pr1[i] - pr1[s];
          if (bcv > NEG / 2) { if (j === 1) { if (Fd[s] > NEG / 2) v = lse(v, Fd[s] + bcv); } else if (s >= 1 && Fd[(j - 1) * W1 + s - 1] > NEG / 2 && lw0[s - 1] > NEG / 2) v = lse(v, Fd[(j - 1) * W1 + s - 1] + lw0[s - 1] + bcv); } }
        Fd[j * W1 + i] = v; } }
    const logZ = Fd[k * W1 + n];
    if (logZ <= NEG / 2) return null;
    const W2 = n + 2; Bd.fill(NEG, 0, (k + 1) * W2);
    for (let i = 0; i <= n; i++) Bd[k * W2 + i] = pr0[n] - pr0[i];
    for (let j = k - 1; j >= 0; j--) { const len = clue[j];
      for (let i = n - 1; i >= 0; i--) { let v = NEG;
        if (Bd[j * W2 + i + 1] > NEG / 2 && lw0[i] > NEG / 2) v = lse(v, lw0[i] + Bd[j * W2 + i + 1]);
        const e = i + len;
        if (e <= n) { const bcv = pr1[e] - pr1[i];
          if (bcv > NEG / 2) { if (j === k - 1) { if (Bd[k * W2 + e] > NEG / 2) v = lse(v, bcv + Bd[k * W2 + e]); } else if (e < n && lw0[e] > NEG / 2 && Bd[(j + 1) * W2 + e + 1] > NEG / 2) v = lse(v, bcv + lw0[e] + Bd[(j + 1) * W2 + e + 1]); } }
        Bd[j * W2 + i] = v; } }
    logW1.fill(NEG, 0, n);
    for (let j = 0; j < k; j++) { const len = clue[j];
      for (let s = 0; s + len <= n; s++) { const e = s + len, bcv = pr1[e] - pr1[s]; if (bcv <= NEG / 2) continue;
        let left; if (j === 0) left = Fd[s]; else { if (s < 1) continue; left = Fd[j * W1 + s - 1] > NEG / 2 && lw0[s - 1] > NEG / 2 ? Fd[j * W1 + s - 1] + lw0[s - 1] : NEG; }
        if (left <= NEG / 2) continue;
        let right; if (j === k - 1) right = Bd[k * W2 + e]; else { if (e >= n) continue; right = lw0[e] > NEG / 2 && Bd[(j + 1) * W2 + e + 1] > NEG / 2 ? lw0[e] + Bd[(j + 1) * W2 + e + 1] : NEG; }
        if (right <= NEG / 2) continue;
        const w = left + bcv + right;
        for (let c = s; c < e; c++) logW1[c] = lse(logW1[c], w); } }
    for (let c = 0; c < n; c++) {
      if (h[c] === 1) { post[c] = 50; continue; }
      if (h[c] === 0) { post[c] = -50; continue; }
      const pc = Math.min(1 - 1e-12, Math.max(1e-12, Math.exp(logW1[c] - logZ)));
      post[c] = Math.log(pc / (1 - pc)); }
    return post;
  }
  function bpSweeps(sweeps) {
    for (let s = 0; s < sweeps; s++) {
      for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) { Lbuf[x] = colMsg[y * W + x]; hd[x] = hard[y * W + x]; }
        if (!softLine(Lbuf.subarray(0, W), hd.subarray(0, W), p.rows[y])) return false;
        for (let x = 0; x < W; x++) { const idx = y * W + x; if (hard[idx] !== -1) continue; const ext = Math.max(-30, Math.min(30, post[x] - colMsg[idx])); rowMsg[idx] = 0.5 * rowMsg[idx] + 0.5 * ext; } }
      for (let x = 0; x < W; x++) { for (let y = 0; y < H; y++) { Lbuf[y] = rowMsg[y * W + x]; hd[y] = hard[y * W + x]; }
        if (!softLine(Lbuf.subarray(0, H), hd.subarray(0, H), p.cols[x])) return false;
        for (let y = 0; y < H; y++) { const idx = y * W + x; if (hard[idx] !== -1) continue; const ext = Math.max(-30, Math.min(30, post[y] - rowMsg[idx])); colMsg[idx] = 0.5 * colMsg[idx] + 0.5 * ext; } } }
    for (let i = 0; i < N; i++) tot[i] = rowMsg[i] + colMsg[i];
    return true;
  }
  function branch(grid) {
    // Candidate lines: fewest unknown cells first (cheap scan), then fewest
    // placements among the best few; branch on its most BP-confident cell.
    const cand = [];
    for (let y = 0; y < H; y++) { let u = 0; for (let x = 0; x < W; x++) if (grid[y * W + x] === U) u++; if (u > 0) cand.push([u, y, 0]); }
    for (let x = 0; x < W; x++) { let u = 0; for (let y = 0; y < H; y++) if (grid[y * W + x] === U) u++; if (u > 0) cand.push([u, x, 1]); }
    if (cand.length === 0) return -1;
    cand.sort((a, b) => a[0] - b[0] || a[2] - b[2] || a[1] - b[1]);
    let bestCell = -1, bestScore = Infinity;
    const CAP = 1e12;
    for (const [, idx, isCol] of cand.slice(0, 6)) {
      let total;
      if (!isCol) { for (let x = 0; x < W; x++) rowBuf[x] = grid[idx * W + x]; total = countLine(rowBuf, p.rows[idx], CAP, null); }
      else { for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + idx]; total = countLine(colBuf, p.cols[idx], CAP, null); }
      work += 4;
      if (total === 0) return -2;
      if (total >= bestScore) continue;
      let bc = -1, bt = -1;
      if (!isCol) { for (let x = 0; x < W; x++) { const c = idx * W + x; if (grid[c] === U && Math.abs(tot[c]) > bt) { bt = Math.abs(tot[c]); bc = c; } } }
      else { for (let y = 0; y < H; y++) { const c = y * W + idx; if (grid[c] === U && Math.abs(tot[c]) > bt) { bt = Math.abs(tot[c]); bc = c; } } }
      bestScore = total; bestCell = bc;
    }
    return bestCell;
  }
  function dfs(grid, dR, dC, useProbe) {
    if (solution || nodes > nodeCap || work > workCap) return;
    nodes++;
    let st = propagate(grid, dR, dC);
    if (st === 'contradiction') return;
    if (st === 'solved') { if (verify(grid)) solution = grid.slice(); return; }
    if (useProbe) {
      st = probe(grid, Math.min(work + 15000, workCap));
      if (st === 'contradiction') return;
      if (st === 'solved') { if (verify(grid)) solution = grid.slice(); return; }
    }
    const cell = branch(grid);
    if (cell < 0) return;
    const vals = tot[cell] >= 0 ? [F, E] : [E, F];
    for (const v of vals) { const g = grid.slice(); g[cell] = v; const dr = new Uint8Array(H), dc = new Uint8Array(W); dr[(cell / W) | 0] = 1; dc[cell % W] = 1; dfs(g, dr, dc, useProbe); if (solution || nodes > nodeCap) return; }
  }
  function runDfs(grid, cap, useProbe) { nodes = 0; nodeCap = cap; dfs(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1), useProbe); return !!solution; }
  let fallback = new Int8Array(N);
  if (N <= 2500) {
    const grid = new Int8Array(N);
    const st = probe(grid, workCap);
    fallback = grid.slice();
    if (st === 'solved' && verify(grid)) return grid;
    if (st === 'stuck' && runDfs(grid.slice(), 4000, false)) return solution;
  }
  hard.fill(-1); rowMsg.fill(0); colMsg.fill(0);
  if (bpSweeps(25)) {
    for (const thr of [5, 8, 10]) {
      const g2 = new Int8Array(N);
      for (let i = 0; i < N; i++) g2[i] = Math.abs(tot[i]) > thr ? (tot[i] >= 0 ? F : E) : U;
      const st = propagate(g2, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
      if (st === 'contradiction') continue;
      if (st === 'solved') { if (verify(g2)) return g2; continue; }
      fallback = g2.slice();
      const pst = probe(g2, Math.min(work + 60000, workCap));
      if (pst === 'contradiction') continue;
      if (pst === 'solved') { if (verify(g2)) return g2; continue; }
      if (runDfs(g2.slice(), 1000, false)) return solution;
      if (work >= workCap) break;
    }
    // Second BP round: condition on the most confident cells, sharpen, retry.
    for (let i = 0; i < N; i++) hard[i] = Math.abs(tot[i]) > 10 ? (tot[i] >= 0 ? 1 : 0) : -1;
    if (bpSweeps(15)) {
      for (const thr of [5, 8, 12]) {
        const g2 = new Int8Array(N);
        for (let i = 0; i < N; i++) g2[i] = hard[i] === 1 ? F : hard[i] === 0 ? E : Math.abs(tot[i]) > thr ? (tot[i] >= 0 ? F : E) : U;
        const st = propagate(g2, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
        if (st === 'contradiction') continue;
        if (st === 'solved') { if (verify(g2)) return g2; continue; }
        const pst = probe(g2, Math.min(work + 60000, workCap));
        if (pst === 'contradiction') continue;
        if (pst === 'solved') { if (verify(g2)) return g2; continue; }
        if (runDfs(g2.slice(), 250, true)) return solution;
      }
    }
  }
  if (N > 2500) {
    const grid = new Int8Array(N);
    const st = probe(grid, workCap);
    if (st === 'solved' && verify(grid)) return grid;
    if (st === 'stuck') { fallback = grid.slice(); if (runDfs(grid.slice(), 1200, false)) return solution; }
  }
  return fallback;
}
for (const id of readdirSync(I).sort()) {
  let w = 0, h = 0, grid = null;
  try {
    const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    w = p.w; h = p.h;
    grid = solve(p);
  } catch (err) { grid = null; }
  const rows = [];
  for (let y = 0; y < h; y++) { let row = ''; for (let x = 0; x < w; x++) row += grid && grid[y * w + x] === F ? '#' : '.'; rows.push(row); }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
