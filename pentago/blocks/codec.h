// Codec for 4^4 blocks of pentago values ("chunks"), made for fast lookups of single boards
//
// A chunk is up to 4^4 = 256 entries of 256 rotations each, where every state is a win, loss, or tie for the
// side to move.  States are coded in a fixed order.  Exact rules about completed lines settle some states for
// free; each of the others gets a logit for win and one for loss, both sums of int8 tables looked up from
//   - counts of each line's stones, for lines in two or three quadrants (Work, filled in by setup)
//   - the same state of up to 14 neighboring entries: one back in each dimension (as is, and turned to match
//     the closest earlier quadrant), two back, and diagonally back
//   - the entry's own states one or two quarter turns away, where already coded
// The rotations are coded in four stages by the sum of the four rotations mod 4, in the order 0, 2, 1, 3, so
// that later stages see all neighbors one turn away.  The two logits pick one of 2048 frequency pairs for an
// 8 lane interleaved rANS coder.  Tables and frequencies are trained offline (model.bin).
//
// The encoder and decoder share run() below and must agree exactly, so any change to the arithmetic here,
// including the order of saturating sums, breaks every existing file.
#pragma once
#include "pentago/utility/simd.h"
#include <cstdint>
#include <cstring>
namespace pentago::blocks {

const int C = 4;    // Chunks have up to C entries along each dimension
const int NL = 8;   // rANS lanes
const int KT = 4;   // Frequency table sets per slice
const int SEQ = 1;  // Stages whose four groups are coded one after another
#define INL static inline __attribute__((always_inline))
inline int pc(const int x) { return __builtin_popcount(x); }

const int STAGES[4] = {0, 2, 1, 3};  // Rotation sums mod 4, in decoding order
const int PQ[6][2] = {{0, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3}, {2, 3}};  // Pairs of quadrants or dimensions
const uint32_t CLOSED = 2048;  // Cell of states already known.  Real cells are below this
const int NNB = 82;  // Neighbor tables: 8 per dimension (rotation of the closest earlier quadrant, and
                     // whether it is adjacent), then 25 for each of two pairs of dimensions

// One slice's model.  Everything is indexed first by stage and by logit (win or loss against tie), and is
// int8 in units of 1/16, except that line weights are 16 times finer.  Tables of 16 are looked up by two
// values
struct Glm {
  int16_t line[4][2][6][12];  // By quadrant pair: lines with 1 to 3 stones of one side only, mine then
                              // theirs, as they are and then summed over quarter turns
  int16_t B[4][2][16];       // Constant, by which dimensions have an earlier neighbor
  int8_t nb[4][2][NNB][16];  // Neighbors one back
  int8_t im[4][2][2][16];    // How many quarter turns from here win for each side at once
  int8_t odd[4][2][4][16];   // Own states one quarter turn away, by quadrant (last two stages)
  int8_t two[4][2][2][16];   // Own states with one quadrant turned by half
  int8_t pr[4][2][2][16];    // Counts of own states with two quarter turns the same way
  int8_t x2[4][2][20][16];   // Neighbors two back, and diagonal ones
  int8_t l3[4][2][4][16];    // Lines in three quadrants, by category
  int8_t sb[4][2][16][16];   // Groups already coded in the same stage (stages below SEQ)
  int8_t w3[4][2];           // The opponent wins one quarter turn from here
};

// model.bin
struct Model {
  Glm g[4];  // By slot
  uint32_t tab[4][KT][4]
              [2049];  // By slot, table set (chosen per chunk by the encoder, in the chunk's first
                       // byte), stage, and cell: frequencies out of 4096, as loss | (loss + tie) << 16
};
INL int slot(int n) { return n < 13 ? 0 : n > 16 ? 3 : n - 13; }  // Slices below 13 share its model

// The 32 lines of five, as 9 bit masks of each quadrant
struct Lines {
  int n;
  int quads[32][3], nq[32];  // The two or three quadrants of each line
  uint16_t m[32][4];
};

// Everything derived from the model, which must outlive it
struct Tables {
  // Aligned copies of the model's tables, by slot, stage, and logit
  u8x16 sb[4][4][2][16], x2[4][4][2][20], l3[4][4][2][4], nb[4][4][2][NNB], odd[4][4][2][4], two[4][4][2][2],
      pairs[4][4][2][2], im[4][4][2][2];
  uint16_t rot9[4][512];  // A side of a quadrant, turned
  u8x16 ren[16];          // Where each lane's next two bytes come from, given which lanes need some
  uint8_t pop[16];
  u8x16 idx[6][16];   // r[a] + 4 r[b] for each pair of quadrants, by vector
  u8x16 lane[4][16];  // Rotation of each quadrant, by vector
  u8x16 sw[4][4];     // Turn quadrants 1 and 2 within a vector
  Lines L;
};

// A chunk's slice, shape, and quadrants, with the side to move first.  Rotations are in lanes ordered by
//   64*(sum of rotations mod 4) + 16*r3 + 4*r2 + r1
// so that each vector v = 4*(sum mod 4) + r3 holds 16 of them
struct Chunk {
  int n;
  int w[4];
  uint16_t q[4][C][2];
};
INL const u8x16& at(const u8x16* T, int s, int r3, int k, int k3) {
  return T[((s + k) & 3) * 4 + ((r3 + k3) & 3)];
}

inline void init(const Model& M, Tables& t) {
  // Stones and lines.  One turn takes stone 3*x+y of a quadrant to 3*(2-y)+x
  for (int m = 0; m < 512; m++) {
    t.rot9[0][m] = m;
    for (int r = 1; r < 4; r++) {
      const int p = t.rot9[r - 1][m];
      int o = 0;
      for (int x = 0; x < 3; x++)
        for (int y = 0; y < 3; y++) o |= (p >> (3 * x + y) & 1) << (3 * (2 - y) + x);
      t.rot9[r][m] = o;
    }
  }
  const int dirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
  Lines& L = t.L;
  L.n = 0;
  for (const auto& d : dirs)
    for (int x = 0; x + 4 * d[0] < 6; x++)
      for (int y = 0; y < 6; y++) {
        if (y + 4 * d[1] < 0 || y + 4 * d[1] > 5) continue;
        const int l = L.n++;
        for (int q = 0; q < 4; q++) L.m[l][q] = 0;
        for (int k = 0; k < 5; k++) {
          const int X = x + k * d[0], Y = y + k * d[1];
          L.m[l][2 * (X / 3) + Y / 3] |= 1 << (3 * (X % 3) + Y % 3);
        }
        L.nq[l] = 0;
        for (int q = 0; q < 4; q++)
          if (L.m[l][q]) L.quads[l][L.nq[l]++] = q;
      }

  // Copy the model's tables
  for (int n = 0; n < 4; n++)
    for (int st = 0; st < 4; st++)
      for (int g = 0; g < 2; g++) {
        const Glm& G = M.g[n];
        memcpy(t.sb[n][st][g], G.sb[st][g], sizeof(t.sb[n][st][g]));
        memcpy(t.x2[n][st][g], G.x2[st][g], sizeof(t.x2[n][st][g]));
        memcpy(t.l3[n][st][g], G.l3[st][g], sizeof(t.l3[n][st][g]));
        memcpy(t.nb[n][st][g], G.nb[st][g], sizeof(t.nb[n][st][g]));
        memcpy(t.odd[n][st][g], G.odd[st][g], sizeof(t.odd[n][st][g]));
        memcpy(t.two[n][st][g], G.two[st][g], sizeof(t.two[n][st][g]));
        memcpy(t.pairs[n][st][g], G.pr[st][g], sizeof(t.pairs[n][st][g]));
        memcpy(t.im[n][st][g], G.im[st][g], sizeof(t.im[n][st][g]));
      }

  // Shuffles
  for (int k = 0; k < 4; k++)
    for (int h = 0; h < 4; h++)
      for (int i = 0; i < 16; i++)
        ((uint8_t*)&t.sw[k][h])[i] = (((i >> 2) + h) & 3) << 2 | (((i & 3) + k) & 3);  // k on r1, h on r2
  for (int v = 0; v < 16; v++)
    for (int i = 0; i < 16; i++) {
      int r[4];
      r[1] = i & 3;
      r[2] = i >> 2;
      r[3] = v & 3;
      r[0] = ((v >> 2) - r[1] - r[2] - r[3]) & 3;
      for (int d = 0; d < 4; d++) ((uint8_t*)&t.lane[d][v])[i] = r[d];
      for (int p = 0; p < 6; p++) ((uint8_t*)&t.idx[p][v])[i] = r[PQ[p][0]] + 4 * r[PQ[p][1]];
    }
  for (int m = 0; m < 16; m++) {
    uint8_t b[16];
    memset(b, 0, 16);  // step() masks out the other bytes
    int k = 0;
    for (int i = 0; i < 4; i++)
      if (m >> i & 1) {
        b[4 * i] = 2 * k;
        b[4 * i + 1] = 2 * k + 1;
        k++;
      }
    memcpy(&t.ren[m], b, 16);
    t.pop[m] = k;
  }
}

// Per-chunk tables, mostly by indices along two or three dimensions, then vector
struct Work {
  u8x16 P[6][C * C][2][16];  // Logits from lines in each pair of quadrants
  u8x16 PF[6][C * C][16];    // Flags for those lines: 1 if some line has 4 of mine and none of theirs, 2 if 5
                           // of mine, 4 and 8 the same for theirs
  u8x16 TG[4][C * C * C][2][16];  // The same for the four lines in three quadrants
  u8x16 TF[4][C * C * C][16];
  int tq[4][3];      // Which quadrants those are
  int ref[4][C][2];  // The closest earlier quadrant in each dimension, and the turn that takes it here
  u8x16 T[C * C * C * C][16];  // Values: 1 = win, 4 = loss, 0 = tie
};

inline void setup(const Model& M, const Tables& t, const Chunk& c, Work& W) {
  const Glm& G = M.g[slot(c.n)];
  for (int d = 0; d < 4; d++)
    for (int i = 1; i < c.w[d]; i++) {
      int best = 99;
      for (int j = i - 1; j >= 0; j--)
        for (int r = 0; r < 4; r++) {
          const int df =
              pc(t.rot9[r][c.q[d][j][0]] ^ c.q[d][i][0]) + pc(t.rot9[r][c.q[d][j][1]] ^ c.q[d][i][1]);
          if (df < best) {
            best = df;
            W.ref[d][i][0] = j;
            W.ref[d][i][1] = r;
          }
        }
    }
  // Codes (mine | theirs << 4) of each line's part in each quadrant, by index and rotation
  alignas(16) uint32_t code[32][3][C];
  for (int l = 0; l < t.L.n; l++)
    for (int k = 0; k < t.L.nq[l]; k++) {
      const int d = t.L.quads[l][k];
      const int m = t.L.m[l][d];
      for (int i = 0; i < c.w[d]; i++) {
        uint32_t x = 0;
        for (int r = 0; r < 4; r++)
          x |= uint32_t(pc(t.rot9[r][c.q[d][i][0]] & m) | pc(t.rot9[r][c.q[d][i][1]] & m) << 4) << 8 * r;
        code[l][k][i] = x;
      }
    }
  const uint8_t key[6] = {1, 2, 3, 0x10, 0x20, 0x30};
  const u8x16 rup[4] = {(u8x16){1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12},
                        (u8x16){3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14},
                        (u8x16){4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3},
                        (u8x16){12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}};
  for (int p = 0; p < 6; p++) {
    const int A = PQ[p][0], B = PQ[p][1];
    int ls[8], nl = 0;
    for (int l = 0; l < t.L.n; l++)
      if (t.L.nq[l] == 2 && t.L.quads[l][0] == A && t.L.quads[l][1] == B) ls[nl++] = l;
    for (int a = 0; a < c.w[A]; a++)
      for (int b = 0; b < c.w[B]; b++) {
        u8x16 cnt[6] = {}, fl = {};
        for (int x = 0; x < nl; x++) {
          const uint32_t ca = code[ls[x]][0][a], cb = code[ls[x]][1][b];
          const u8x16 va = (u8x16)(u32x4){ca, ca, ca, ca},
                      vb = swizzle((u8x16)(u32x4){cb, 0, 0, 0},
                                   (u8x16){0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3});
          const u8x16 k = va + vb;
          for (int z = 0; z < 6; z++) cnt[z] -= (u8x16)(k == splat<u8x16>(key[z]));
          fl |= ((u8x16)(k == splat<u8x16>(4)) & 1) | ((u8x16)(k == splat<u8x16>(5)) & 2) |
                ((u8x16)(k == splat<u8x16>(0x40)) & 4) | ((u8x16)(k == splat<u8x16>(0x50)) & 8);
        }
        u8x16 av[6];
        for (int z = 0; z < 6; z++)
          av[z] = swizzle(cnt[z], rup[0]) + swizzle(cnt[z], rup[1]) + swizzle(cnt[z], rup[2]) +
                  swizzle(cnt[z], rup[3]) + cnt[z] * 4;
        const int ix = a * C + b;
        for (int v = 0; v < 16; v++) W.PF[p][ix][v] = swizzle(fl, t.idx[p][v]);

        for (int st = 0; st < 4; st++)
          for (int g = 0; g < 2; g++) {
            i16x8 lo = {}, hi = {};
            for (int z = 0; z < 6; z++) {
              const int16_t w1 = G.line[st][g][p][z], w2 = G.line[st][g][p][6 + z];
              lo += widen_lo((i8x16)cnt[z]) * w1 + widen_lo((i8x16)av[z]) * w2;
              hi += widen_hi((i8x16)cnt[z]) * w1 + widen_hi((i8x16)av[z]) * w2;
            }
            const u8x16 Q = narrow_saturate((lo + 8) >> 4, (hi + 8) >> 4);
            for (int r3 = 0; r3 < 4; r3++) {
              const int v = STAGES[st] * 4 + r3;
              W.P[p][ix][g][v] = swizzle(Q, t.idx[p][v]);
            }
          }
      }
  }
  int nt = 0;
  for (int l = 0; l < t.L.n; l++)
    if (t.L.nq[l] == 3) {
      const int* q = t.L.quads[l];
      memcpy(W.tq[nt], q, 12);
      auto ex = [&](uint32_t x, int d, int v) { return swizzle((u8x16)(u32x4){x, 0, 0, 0}, t.lane[d][v]); };
      for (int v = 0; v < 16; v++) {
        u8x16 e[3][C];
        for (int k = 0; k < 3; k++)
          for (int i = 0; i < c.w[q[k]]; i++) e[k][i] = ex(code[l][k][i], q[k], v);
        for (int a = 0; a < c.w[q[0]]; a++)
          for (int b = 0; b < c.w[q[1]]; b++) {
            const u8x16 ab = e[0][a] + e[1][b];
            for (int d = 0; d < c.w[q[2]]; d++) {
              const u8x16 k = ab + e[2][d];
              const int tri = (a * C + b) * C + d;
              W.TF[nt][tri][v] = ((u8x16)(k == splat<u8x16>(4)) & 1) | ((u8x16)(k == splat<u8x16>(5)) & 2) |
                                 ((u8x16)(k == splat<u8x16>(0x40)) & 4) |
                                 ((u8x16)(k == splat<u8x16>(0x50)) & 8);
              // Category of the line: 0 empty, 1 to 5 mine only, 6 to 10 theirs only, 15 dead
              const u8x16 lo = k & 15, hi = k >> 4;
              const u8x16 cat = hi == 0 ? lo : lo == 0 ? hi + 5 : splat<u8x16>(15);
              const int st = STAGES[v >> 2];
              for (int g = 0; g < 2; g++) W.TG[nt][tri][g][v] = swizzle(t.l3[slot(c.n)][st][g][nt], cat);
            }
          }
      }
      nt++;
    }
}

// Predict and code every state.  S.step(stage, group, cells, known mask, values) codes 16 lanes, where values
// are 1 = win, 4 = loss, 0 = tie.  Stops after entry last if that is given: entries only depend on earlier ones
template<class S> inline void run(const Model& M, const Tables& t, const Chunk& c, Work& W, S& S_,
                                  const int last = -1) {
  setup(M, t, c, W);
  const int* w = c.w;
  const int sl = slot(c.n);
  const Glm& G = M.g[sl];
  const int str[4] = {C * C * C, C * C, C, 1};
  static const u8x16 zero[16] = {};
  int j[4];
  for (j[0] = 0; j[0] < w[0]; j[0]++)
    for (j[1] = 0; j[1] < w[1]; j[1]++)
      for (j[2] = 0; j[2] < w[2]; j[2]++) {
        u8x16 base[2][16];
        u8x16 bf[16];
        for (int g = 0; g < 2; g++)
          for (int v = 0; v < 16; v++)
            base[g][v] =
                add_saturate(add_saturate(W.P[0][j[0] * C + j[1]][g][v], W.P[1][j[0] * C + j[2]][g][v]),
                             W.P[2][j[1] * C + j[2]][g][v]);
        for (int v = 0; v < 16; v++)
          bf[v] = W.PF[0][j[0] * C + j[1]][v] | W.PF[1][j[0] * C + j[2]][v] | W.PF[2][j[1] * C + j[2]][v];
        for (j[3] = 0; j[3] < w[3]; j[3]++) {
          const int e = j[0] * str[0] + j[1] * str[1] + j[2] * str[2] + j[3];
          u8x16* T = W.T[e];
          S_.entry(e);
          const auto* p3 = &W.P[3][j[0] * C + j[3]];
          const auto* p4 = &W.P[4][j[1] * C + j[3]];
          const auto* p5 = &W.P[5][j[2] * C + j[3]];
          const u8x16* tf[4];
          const u8x16(*tg[4])[16];
          int tix[4];
          for (int k = 0; k < 4; k++) {
            tix[k] = (j[W.tq[k][0]] * C + j[W.tq[k][1]]) * C + j[W.tq[k][2]];
            tf[k] = W.TF[k][tix[k]];
            tg[k] = W.TG[k][tix[k]];
          }
          // Rules: states where either side already has five, or where the side to move has four and an empty
          // spot (a win, after any turn), are known, as are those one turn from a win
          u8x16 F[16], a0[16], a1[16], im[16], known[16], T16[16];
          for (int v = 0; v < 16; v++) {
            F[v] = bf[v] | W.PF[3][j[0] * C + j[3]][v] | W.PF[4][j[1] * C + j[3]][v] |
                   W.PF[5][j[2] * C + j[3]][v] | tf[0][v] | tf[1][v] | tf[2][v] | tf[3][v];
            const u8x16 f0 = (u8x16)((F[v] & 2) != 0), f1 = (u8x16)((F[v] & 8) != 0);
            a0[v] = (u8x16)((F[v] & 3) != 0);
            a1[v] = (u8x16)((F[v] & 12) != 0);
            im[v] = (a0[v] & ~f1 & 16) | (a1[v] & ~f0 & 1);
          }
#define SH(T, s, r3)                                                                              \
  const u8x16 x0u = at(T, s, r3, 1, 0), x0d = at(T, s, r3, 3, 0), x1u = swizzle(x0u, t.sw[1][0]), \
              x1d = swizzle(x0d, t.sw[3][0]), x2u = swizzle(x0u, t.sw[0][1]),                     \
              x2d = swizzle(x0d, t.sw[0][3]), x3u = at(T, s, r3, 1, 1), x3d = at(T, s, r3, 3, 3);
          u8x16 ww[16];
          for (int s = 0; s < 4; s++)
            for (int r3 = 0; r3 < 4; r3++) {
              const int v = s * 4 + r3;
              SH(im, s, r3) const u8x16 o = x0u | x0d | x1u | x1d | x2u | x2d | x3u | x3d;
              const u8x16 w0 = a0[v] | (u8x16)((o & 16) != 0), w1 = a1[v] | (u8x16)((o & 1) != 0);
              ww[v] = (w0 & 16) | (w1 & 1);
              const u8x16 f0 = (u8x16)((F[v] & 2) != 0), f1 = (u8x16)((F[v] & 8) != 0);
              known[v] = f0 | f1 | w0;
              T[v] = (f0 & f1) ? splat<u8x16>(0) : f0 ? splat<u8x16>(1) : f1 ? splat<u8x16>(4) : (w0 & 1);
            }
          // Neighbors
          const u8x16 *sm[4], *al[4];
          int rk[4], nx[6], cx[4];
          int bi = 0;
          for (int d = 0; d < 4; d++) {
            sm[d] = al[d] = zero;
            rk[d] = 0;
            nx[d] = 8 * d;
            cx[d] = 0;
            if (j[d]) {
              bi |= 1 << d;
              sm[d] = W.T[e - str[d]];
              al[d] = W.T[e - (j[d] - W.ref[d][j[d]][0]) * str[d]];
              rk[d] = W.ref[d][j[d]][1];
              nx[d] = 8 * d + rk[d] + 4 * (W.ref[d][j[d]][0] == j[d] - 1);
              cx[d] = 1 + rk[d];
            }
          }
          nx[4] = 32 + cx[0] + 5 * cx[1];
          nx[5] = 57 + cx[2] + 5 * cx[3];
          // Two back, and diagonal neighbors, in pairs
          const u8x16 *tb[4], *dg[6];
          for (int d = 0; d < 4; d++) tb[d] = j[d] >= 2 ? W.T[e - 2 * str[d]] : zero;
          for (int p = 0; p < 6; p++)
            dg[p] = j[PQ[p][0]] && j[PQ[p][1]] ? W.T[e - str[PQ[p][0]] - str[PQ[p][1]]] : zero;
          const int nx2[5] = {
              (tb[0] != zero) + 2 * (tb[1] != zero), 4 + (tb[2] != zero) + 2 * (tb[3] != zero),
              8 + (dg[0] != zero) + 2 * (dg[5] != zero), 12 + (dg[1] != zero) + 2 * (dg[4] != zero),
              16 + (dg[2] != zero) + 2 * (dg[3] != zero)};
          auto stage = [&](const int st) __attribute__((always_inline)) {
            const int s = STAGES[st];
            const int16_t b0[2] = {G.B[st][0][bi], G.B[st][1][bi]};
            // Predict the stage's 64 states, then code them, so that prediction never waits for the coder
            i16x8 cells[4][2];
            bool open[4];
            u8x16 pv1 = {}, pv2 = {}, pv3 = {};
            auto flush = [&](const int r3) __attribute__((always_inline)) {
              const int v = s * 4 + r3;
              u8x16 x = T[v];
              if (open[r3]) {
                S_.step(st, v, (const uint16_t*)cells[r3], known[v], x);
                T[v] = x;
              }
              T16[v] = (x & 1) | ((x & 4) << 2);
              pv3 = pv2;
              pv2 = pv1;
              pv1 = x;
            };
            // In the first SEQ stages the four groups are coded one after another, each predicted from the
            // ones before: one quadrant turned back, another forward
            for (int r3 = 0; r3 < 4; r3++) {
              const int v = s * 4 + r3;
              open[r3] = !all_nonzero(known[v]);
              if (!open[r3]) {
                if (st < SEQ) flush(r3);
                continue;
              }
              u8x16 n[6];
              {
                const int k0 = rk[0], k1 = rk[1], k2 = rk[2], k3 = rk[3];
                const u8x16 up[4] = {at(al[0], s, r3, k0, 0), swizzle(at(al[1], s, r3, k1, 0), t.sw[k1][0]),
                                     swizzle(at(al[2], s, r3, k2, 0), t.sw[0][k2]), at(al[3], s, r3, k3, k3)};
                const u8x16 dn[4] = {at(al[0], s, r3, 4 - k0, 0),
                                     swizzle(at(al[1], s, r3, 4 - k1, 0), t.sw[(4 - k1) & 3][0]),
                                     swizzle(at(al[2], s, r3, 4 - k2, 0), t.sw[0][(4 - k2) & 3]),
                                     at(al[3], s, r3, 4 - k3, 4 - k3)};
                for (int d = 0; d < 4; d++) n[d] = sm[d][v] + up[d] * 2;
                n[4] = dn[0] + dn[1] * 2;
                n[5] = dn[2] + dn[3] * 2;
              }
              const u8x16 n2[5] = {tb[0][v] + tb[1][v] * 2, tb[2][v] + tb[3][v] * 2, dg[0][v] + dg[5][v] * 2,
                                   dg[1][v] + dg[4][v] * 2, dg[2][v] + dg[3][v] * 2};
              u8x16 ic;
              {
                SH(ww, s, r3) ic = x0u + x0d + x1u + x1d + x2u + x2d + x3u + x3d;
              }
              u8x16 od[4];
              if (st >= 2) {
                SH(T, s, r3) od[0] = x0u + x0d * 2;
                od[1] = x1u + x1d * 2;
                od[2] = x2u + x2d * 2;
                od[3] = x3u + x3d * 2;
              }
              u8x16 t2[2], pr;
              if (st & 1) {
                const u8x16 h = at(T, s, r3, 2, 0);
                t2[0] = h + swizzle(h, t.sw[2][0]) * 2;
                t2[1] = swizzle(h, t.sw[0][2]) + at(T, s, r3, 2, 2) * 2;
                // Both quarter turns the same way: total 2, from the earlier stage of the same parity
                const u8x16 a = at(T16, s, r3, 2, 0), b1 = at(T16, s, r3, 2, 1), b3 = at(T16, s, r3, 2, 3);
                pr = swizzle(a, t.sw[1][0]) + swizzle(a, t.sw[3][0]) + swizzle(a, t.sw[0][1]) +
                     swizzle(a, t.sw[0][3]) + b1 + b3 + swizzle(a, t.sw[1][1]) + swizzle(a, t.sw[3][3]) +
                     swizzle(b1, t.sw[1][0]) + swizzle(b3, t.sw[3][0]) + swizzle(b1, t.sw[0][1]) +
                     swizzle(b3, t.sw[0][3]);
              }
              // Saturating sums as a balanced tree, for a short dependency chain
              u8x16 lg[2];
              for (int g = 0; g < 2; g++) {
                u8x16 tm[40];
                int nt = 0;
                auto add = [&](u8x16 y) __attribute__((always_inline)) { tm[nt++] = y; };
                add(base[g][v]);
                add((*p3)[g][v]);
                add((*p4)[g][v]);
                add((*p5)[g][v]);
                add(splat<u8x16>((uint8_t)b0[g]));
                for (int k = 0; k < 6; k++) add(swizzle(t.nb[sl][st][g][nx[k]], n[k]));
                for (int k = 0; k < 5; k++) add(swizzle(t.x2[sl][st][g][nx2[k]], n2[k]));
                for (int k = 0; k < 4; k++) add(tg[k][g][v]);
                if (st < SEQ) {
                  const u8x16 a = pv1, b = pv2;
                  add(swizzle(t.sb[sl][st][g][r3], a + swizzle(a, t.sw[1][0]) * 2));
                  add(swizzle(t.sb[sl][st][g][4 + r3], swizzle(a, t.sw[0][1]) + b * 2));
                  // Farther siblings: for the last group the first is one step ahead, and for the third the
                  // first is two back.  Unused tables are zero
                  const int l = r3 == 3;
                  const u8x16 ml = splat<u8x16>(l ? 255 : 0), f = (pv3 & ml) | (pv2 & ~ml),
                              u = swizzle(pv2, t.sw[1][0]),
                              c0 =
                                  swizzle(f, t.sw[l ? 0 : 1][0]) + swizzle(f, t.sw[l ? 3 : 0][l ? 0 : 1]) * 2,
                              c1 = (swizzle(f, t.sw[0][3]) + u * 2) & ml;
                  add(swizzle(t.sb[sl][st][g][8 + r3], c0));
                  add(swizzle(t.sb[sl][st][g][12 + r3], c1));
                }  // always two terms, so that the sum's tree has a fixed shape
                add(swizzle(t.im[sl][st][g][0], ic & 15));
                add(swizzle(t.im[sl][st][g][1], ic >> 4));
                add((u8x16)((ww[v] & 1) != 0) & splat<u8x16>((uint8_t)G.w3[st][g]));
                if (st >= 2)
                  for (int q = 0; q < 4; q++) add(swizzle(t.odd[sl][st][g][q], od[q]));
                if (st & 1) {
                  add(swizzle(t.two[sl][st][g][0], t2[0]));
                  add(swizzle(t.two[sl][st][g][1], t2[1]));
                  add(swizzle(t.pairs[sl][st][g][0], pr & 15));
                  add(swizzle(t.pairs[sl][st][g][1], pr >> 4));
                }
                for (int n = nt; n > 1; n = (n + 1) / 2) {
                  for (int i = 0; i < n / 2; i++) tm[i] = add_saturate(tm[2 * i], tm[2 * i + 1]);
                  if (n & 1) tm[n / 2] = tm[n - 1];
                }
                lg[g] = tm[0];
              }
              // Cells: 64 of 1/4 for the win logit, 32 of 1/2 for the loss logit
              i16x8* cell = cells[r3];
              const u8x16 kn = known[v], ca = (lg[0] ^ 128) >> 2, cb = (lg[1] ^ 128) >> 3;
              for (int h = 0; h < 2; h++) {
                const i16x8 a = h ? widen_hi((i8x16)ca) : widen_lo((i8x16)ca),
                            b = h ? widen_hi((i8x16)cb) : widen_lo((i8x16)cb),
                            k = h ? widen_hi((i8x16)kn) : widen_lo((i8x16)kn);
                cell[h] = k ? k * 0 + 2048 : a * 32 + b;
              }
              if (st < SEQ) flush(r3);
            }
            if (st >= SEQ)
              for (int r3 = 0; r3 < 4; r3++) flush(r3);
          };
          stage(0);
          stage(1);
          stage(2);
          stage(3);
          if (e == last) return;
        }
      }
}

// The stream needs 8 readable bytes past end.  A corrupt stream never reads farther: check ok() afterwards
struct Dec {
  bool ok() const {
    // Everything was read, and every lane is back where the encoder began
    for (int l = 0; l < NL; l++)
      if (((const uint32_t*)x)[l] != 65536) return false;
    return p == end;
  }
  u32x4 x[NL / 4];
  const uint8_t* p;
  const uint8_t* end;
  const uint32_t (*tab)[2049];
  const Tables& t;
  inline __attribute__((always_inline)) void entry(int) {}
  inline __attribute__((always_inline)) void step(int st, int, const uint16_t* cell, u8x16 kn, u8x16& T) {
    const uint32_t* tb = tab[st];
    u32x4 sy[4];
    for (int h = 0; h < 4; h++) {
      u32x4& X = x[h & (NL / 4 - 1)];
      const u32x4 e = {tb[cell[4 * h]], tb[cell[4 * h + 1]], tb[cell[4 * h + 2]], tb[cell[4 * h + 3]]};
      const u32x4 c1 = e & 0xffff, c2 = e >> 16, s = X & 4095, q = X >> 12, m1 = (u32x4)(s >= c1),
                  m2 = (u32x4)(s >= c2);
      // All three candidates at once, to keep the chain through the state short.  Renormalization is rare, so
      // branch on it
      const u32x4 y0 = c1 * q + s, y1 = (c2 - c1) * q + (s - c1), y2 = (4096 - c2) * q + (s - c2),
                  y = (y2 & m2) | (~m2 & ((y1 & m1) | (y0 & ~m1)));
      const u32x4 m = (u32x4)(y < 65536);
      const int k = bitmask((i32x4)m);
      if (__builtin_expect(k != 0, 0)) {
        u8x16 w;
        memcpy(&w, p, 8);
        w = swizzle(__builtin_shufflevector(w, w, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7), t.ren[k]);
        X = (y & ~m) | (((y << 16) | ((u32x4)w & 0xffff)) & m);
        p += 2 * t.pop[k];
        p = p < end ? p : end;
      } else
        X = y;
      sy[h] = (~m1 & 4) | (m2 & 1);  // Loss first, then tie, then win
    }
    const u8x16 a = __builtin_shufflevector((u8x16)sy[0], (u8x16)sy[1], 0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8,
                                            12, 16, 20, 24, 28),
                b = __builtin_shufflevector((u8x16)sy[2], (u8x16)sy[3], 0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8,
                                            12, 16, 20, 24, 28);
    const u8x16 r = __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
    T = (T & kn) | (r & ~kn);
  }
};
#undef SH
#undef INL
}  // namespace pentago::blocks
