// Web worker for the wasm midsolvers.  Each message is {board, threads, cascade, tie}: threads = 0 runs
// the dense midsolve, otherwise the tiled solver with that many participants, after trying the cheap
// prover cascade first if cascade is set.  tie says the board is known to be a tie, so the tiled solver
// needs only one pass.  The page starts a fresh worker per solve, since the wasm bump allocator never
// frees.

import {cascade, midsolve, midsolve_tiled} from './mid_sync.js'

onmessage = async e => {
  try {
    const {board, threads, cascade: cheap, tie} = e.data
    postMessage((cheap && await cascade(board)) ||
                await (threads ? midsolve_tiled(board, threads, null, tie) : midsolve(board)))
  } catch (x) {
    // Only Errors survive postMessage reliably (an ErrorEvent can't be cloned at all)
    postMessage(x instanceof Error ? x : Error(x?.message || String(x)))
  }
}
