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
#ifdef __wasm__
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <wasm_simd128.h>
#else
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#endif
namespace pentago::blocks {

const int C = 4;    // Chunks have up to C entries along each dimension
const int NL = 8;   // rANS lanes
const int KT = 4;   // Frequency table sets per slice
const int SEQ = 1;  // Stages whose four groups are coded one after another
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef int16_t i16;
typedef u8 v8 __attribute__((vector_size(16)));
typedef int8_t vs8 __attribute__((vector_size(16)));
typedef i16 v16 __attribute__((vector_size(16)));
typedef u32 v32 __attribute__((vector_size(16)));
#define INL static inline __attribute__((always_inline))

// SIMD helpers: table lookup (0 if the high bit is set), sign extending halves, one bit per lane, all bytes
// nonzero, saturating signed add, and saturating narrowing
#ifdef __wasm__
INL v8 swz(v8 t, v8 i) { return (v8)wasm_i8x16_swizzle((v128_t)t, (v128_t)i); }
INL v16 wlo(vs8 a) { return (v16)wasm_i16x8_extend_low_i8x16((v128_t)a); }
INL v16 whi(vs8 a) { return (v16)wasm_i16x8_extend_high_i8x16((v128_t)a); }
INL int mask4(v32 m) { return wasm_i32x4_bitmask((v128_t)m); }
INL bool all1(v8 m) { return wasm_i8x16_all_true((v128_t)m); }
INL v8 sad(v8 a, v8 b) { return (v8)wasm_i8x16_add_sat((v128_t)a, (v128_t)b); }
INL v8 nar(v16 a, v16 b) { return (v8)wasm_i8x16_narrow_i16x8((v128_t)a, (v128_t)b); }
#else
INL v8 swz(v8 t, v8 i) { return (v8)vqtbl1q_u8((uint8x16_t)t, (uint8x16_t)i); }
INL v16 wlo(vs8 a) { return (v16)vmovl_s8(vget_low_s8((int8x16_t)a)); }
INL v16 whi(vs8 a) { return (v16)vmovl_high_s8((int8x16_t)a); }
INL int mask4(v32 m) {
  const uint32x4_t k = {1, 2, 4, 8};
  return vaddvq_u32(vandq_u32((uint32x4_t)m, k));
}
INL bool all1(v8 m) { return vminvq_u8((uint8x16_t)m) != 0; }
INL v8 sad(v8 a, v8 b) { return (v8)vqaddq_s8((int8x16_t)a, (int8x16_t)b); }
INL v8 nar(v16 a, v16 b) { return (v8)vcombine_s8(vqmovn_s16((int16x8_t)a), vqmovn_s16((int16x8_t)b)); }
#endif
INL v8 spl(u8 x) { return (v8){x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x}; }
inline int pc(const int x) { return __builtin_popcount(x); }

const int STAGES[4] = {0, 2, 1, 3};  // Rotation sums mod 4, in decoding order
const int PQ[6][2] = {{0, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3}, {2, 3}};  // Pairs of quadrants or dimensions
const u32 CLOSED = 2048;  // Cell of states already known.  Real cells are below this
const int NNB = 82;       // Neighbor tables: 8 per dimension (rotation of the closest earlier quadrant, and
                          // whether it is adjacent), then 25 for each of two pairs of dimensions

// One slice's model.  Everything is indexed first by stage and by logit (win or loss against tie), and is
// int8 in units of 1/16, except that line weights are 16 times finer.  Tables of 16 are looked up by two
// values
struct Glm {
  i16 line[4][2][6][12];  // By quadrant pair: lines with 1 to 3 stones of one side only, mine then theirs, as
                          // they are and then summed over quarter turns
  i16 B[4][2][16];        // Constant, by which dimensions have an earlier neighbor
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
  Glm g[4];                 // By slot
  u32 tab[4][KT][4][2049];  // By slot, table set (chosen per chunk by the encoder, in the chunk's first
                            // byte), stage, and cell: frequencies out of 4096, as loss | (loss + tie) << 16
};
INL int slot(int n) { return n < 13 ? 0 : n > 16 ? 3 : n - 13; }  // Slices below 13 share its model

// The 32 lines of five, as 9 bit masks of each quadrant
struct Lines {
  int n;
  int quads[32][3], nq[32];  // The two or three quadrants of each line
  u16 m[32][4];
};

// Everything derived from the model, which must outlive it
struct Tables {
  // Aligned copies of the model's tables, by slot, stage, and logit
  v8 sb[4][4][2][16], x2[4][4][2][20], l3[4][4][2][4], nb[4][4][2][NNB], odd[4][4][2][4], two[4][4][2][2],
      pairs[4][4][2][2], im[4][4][2][2];
  u16 rot9[4][512];  // A side of a quadrant, turned
  v8 ren[16];        // Where each lane's next two bytes come from, given which lanes need some
  u8 pop[16];
  v8 idx[6][16];   // r[a] + 4 r[b] for each pair of quadrants, by vector
  v8 lane[4][16];  // Rotation of each quadrant, by vector
  v8 sw[4][4];     // Turn quadrants 1 and 2 within a vector
  Lines L;
};

// A chunk's slice, shape, and quadrants, with the side to move first.  Rotations are in lanes ordered by
//   64*(sum of rotations mod 4) + 16*r3 + 4*r2 + r1
// so that each vector v = 4*(sum mod 4) + r3 holds 16 of them
struct Chunk {
  int n;
  int w[4];
  u16 q[4][C][2];
};
INL const v8& at(const v8* T, int s, int r3, int k, int k3) { return T[((s + k) & 3) * 4 + ((r3 + k3) & 3)]; }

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
        ((u8*)&t.sw[k][h])[i] = (((i >> 2) + h) & 3) << 2 | (((i & 3) + k) & 3);  // k on r1, h on r2
  for (int v = 0; v < 16; v++)
    for (int i = 0; i < 16; i++) {
      int r[4];
      r[1] = i & 3;
      r[2] = i >> 2;
      r[3] = v & 3;
      r[0] = ((v >> 2) - r[1] - r[2] - r[3]) & 3;
      for (int d = 0; d < 4; d++) ((u8*)&t.lane[d][v])[i] = r[d];
      for (int p = 0; p < 6; p++) ((u8*)&t.idx[p][v])[i] = r[PQ[p][0]] + 4 * r[PQ[p][1]];
    }
  for (int m = 0; m < 16; m++) {
    u8 b[16];
    memset(b, 255, 16);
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
  v8 P[6][C * C][2][16];  // Logits from lines in each pair of quadrants
  v8 PF[6][C * C][16];    // Flags for those lines: 1 if some line has 4 of mine and none of theirs, 2 if 5 of
                          // mine, 4 and 8 the same for theirs
  v8 TG[4][C * C * C][2][16];  // The same for the four lines in three quadrants
  v8 TF[4][C * C * C][16];
  int tq[4][3];             // Which quadrants those are
  int ref[4][C][2];         // The closest earlier quadrant in each dimension, and the turn that takes it here
  v8 T[C * C * C * C][16];  // Values: 1 = win, 4 = loss, 0 = tie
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
  alignas(16) u32 code[32][3][C];
  for (int l = 0; l < t.L.n; l++)
    for (int k = 0; k < t.L.nq[l]; k++) {
      const int d = t.L.quads[l][k];
      const int m = t.L.m[l][d];
      for (int i = 0; i < c.w[d]; i++) {
        u32 x = 0;
        for (int r = 0; r < 4; r++)
          x |= u32(pc(t.rot9[r][c.q[d][i][0]] & m) | pc(t.rot9[r][c.q[d][i][1]] & m) << 4) << 8 * r;
        code[l][k][i] = x;
      }
    }
  const u8 key[6] = {1, 2, 3, 0x10, 0x20, 0x30};
  const v8 rup[4] = {(v8){1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12},
                     (v8){3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14},
                     (v8){4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3},
                     (v8){12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}};
  for (int p = 0; p < 6; p++) {
    const int A = PQ[p][0], B = PQ[p][1];
    int ls[8], nl = 0;
    for (int l = 0; l < t.L.n; l++)
      if (t.L.nq[l] == 2 && t.L.quads[l][0] == A && t.L.quads[l][1] == B) ls[nl++] = l;
    for (int a = 0; a < c.w[A]; a++)
      for (int b = 0; b < c.w[B]; b++) {
        v8 cnt[6] = {}, fl = {};
        for (int x = 0; x < nl; x++) {
          const u32 ca = code[ls[x]][0][a], cb = code[ls[x]][1][b];
          const v8 va = (v8)(v32){ca, ca, ca, ca},
                   vb = swz((v8)(v32){cb, 0, 0, 0}, (v8){0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3});
          const v8 k = va + vb;
          for (int z = 0; z < 6; z++) cnt[z] -= (v8)(k == spl(key[z]));
          fl |= ((v8)(k == spl(4)) & 1) | ((v8)(k == spl(5)) & 2) | ((v8)(k == spl(0x40)) & 4) |
                ((v8)(k == spl(0x50)) & 8);
        }
        v8 av[6];
        for (int z = 0; z < 6; z++)
          av[z] = swz(cnt[z], rup[0]) + swz(cnt[z], rup[1]) + swz(cnt[z], rup[2]) + swz(cnt[z], rup[3]) +
                  cnt[z] * 4;
        const int ix = a * C + b;
        for (int v = 0; v < 16; v++) W.PF[p][ix][v] = swz(fl, t.idx[p][v]);

        for (int st = 0; st < 4; st++)
          for (int g = 0; g < 2; g++) {
            v16 lo = {}, hi = {};
            for (int z = 0; z < 6; z++) {
              const i16 w1 = G.line[st][g][p][z], w2 = G.line[st][g][p][6 + z];
              lo += wlo((vs8)cnt[z]) * w1 + wlo((vs8)av[z]) * w2;
              hi += whi((vs8)cnt[z]) * w1 + whi((vs8)av[z]) * w2;
            }
            const v8 Q = nar((lo + 8) >> 4, (hi + 8) >> 4);
            for (int r3 = 0; r3 < 4; r3++) {
              const int v = STAGES[st] * 4 + r3;
              W.P[p][ix][g][v] = swz(Q, t.idx[p][v]);
            }
          }
      }
  }
  int nt = 0;
  for (int l = 0; l < t.L.n; l++)
    if (t.L.nq[l] == 3) {
      const int* q = t.L.quads[l];
      memcpy(W.tq[nt], q, 12);
      auto ex = [&](u32 x, int d, int v) { return swz((v8)(v32){x, 0, 0, 0}, t.lane[d][v]); };
      for (int v = 0; v < 16; v++) {
        v8 e[3][C];
        for (int k = 0; k < 3; k++)
          for (int i = 0; i < c.w[q[k]]; i++) e[k][i] = ex(code[l][k][i], q[k], v);
        for (int a = 0; a < c.w[q[0]]; a++)
          for (int b = 0; b < c.w[q[1]]; b++) {
            const v8 ab = e[0][a] + e[1][b];
            for (int d = 0; d < c.w[q[2]]; d++) {
              const v8 k = ab + e[2][d];
              const int tri = (a * C + b) * C + d;
              W.TF[nt][tri][v] = ((v8)(k == spl(4)) & 1) | ((v8)(k == spl(5)) & 2) |
                                 ((v8)(k == spl(0x40)) & 4) | ((v8)(k == spl(0x50)) & 8);
              // Category of the line: 0 empty, 1 to 5 mine only, 6 to 10 theirs only, 15 dead
              const v8 lo = k & 15, hi = k >> 4;
              const v8 cat = hi == 0 ? lo : lo == 0 ? hi + 5 : spl(15);
              const int st = STAGES[v >> 2];
              for (int g = 0; g < 2; g++) W.TG[nt][tri][g][v] = swz(t.l3[slot(c.n)][st][g][nt], cat);
            }
          }
      }
      nt++;
    }
}

// Predict and code every state.  S.step(stage, group, cells, known mask, values) codes 16 lanes, where values
// are 1 = win, 4 = loss, 0 = tie
template<class S> inline void run(const Model& M, const Tables& t, const Chunk& c, Work& W, S& S_) {
  setup(M, t, c, W);
  const int* w = c.w;
  const int sl = slot(c.n);
  const Glm& G = M.g[sl];
  const int str[4] = {C * C * C, C * C, C, 1};
  static const v8 zero[16] = {};
  int j[4];
  for (j[0] = 0; j[0] < w[0]; j[0]++)
    for (j[1] = 0; j[1] < w[1]; j[1]++)
      for (j[2] = 0; j[2] < w[2]; j[2]++) {
        v8 base[2][16];
        v8 bf[16];
        for (int g = 0; g < 2; g++)
          for (int v = 0; v < 16; v++)
            base[g][v] = sad(sad(W.P[0][j[0] * C + j[1]][g][v], W.P[1][j[0] * C + j[2]][g][v]),
                             W.P[2][j[1] * C + j[2]][g][v]);
        for (int v = 0; v < 16; v++)
          bf[v] = W.PF[0][j[0] * C + j[1]][v] | W.PF[1][j[0] * C + j[2]][v] | W.PF[2][j[1] * C + j[2]][v];
        for (j[3] = 0; j[3] < w[3]; j[3]++) {
          const int e = j[0] * str[0] + j[1] * str[1] + j[2] * str[2] + j[3];
          v8* T = W.T[e];
          S_.entry(e);
          const auto* p3 = &W.P[3][j[0] * C + j[3]];
          const auto* p4 = &W.P[4][j[1] * C + j[3]];
          const auto* p5 = &W.P[5][j[2] * C + j[3]];
          const v8* tf[4];
          const v8(*tg[4])[16];
          int tix[4];
          for (int k = 0; k < 4; k++) {
            tix[k] = (j[W.tq[k][0]] * C + j[W.tq[k][1]]) * C + j[W.tq[k][2]];
            tf[k] = W.TF[k][tix[k]];
            tg[k] = W.TG[k][tix[k]];
          }
          // Rules: states where either side already has five, or where the side to move has four and an empty
          // spot (a win, after any turn), are known, as are those one turn from a win
          v8 F[16], a0[16], a1[16], im[16], known[16], T16[16];
          for (int v = 0; v < 16; v++) {
            F[v] = bf[v] | W.PF[3][j[0] * C + j[3]][v] | W.PF[4][j[1] * C + j[3]][v] |
                   W.PF[5][j[2] * C + j[3]][v] | tf[0][v] | tf[1][v] | tf[2][v] | tf[3][v];
            const v8 f0 = (v8)((F[v] & 2) != 0), f1 = (v8)((F[v] & 8) != 0);
            a0[v] = (v8)((F[v] & 3) != 0);
            a1[v] = (v8)((F[v] & 12) != 0);
            im[v] = (a0[v] & ~f1 & 16) | (a1[v] & ~f0 & 1);
          }
#define SH(T, s, r3)                                                                           \
  const v8 x0u = at(T, s, r3, 1, 0), x0d = at(T, s, r3, 3, 0), x1u = swz(x0u, t.sw[1][0]),     \
           x1d = swz(x0d, t.sw[3][0]), x2u = swz(x0u, t.sw[0][1]), x2d = swz(x0d, t.sw[0][3]), \
           x3u = at(T, s, r3, 1, 1), x3d = at(T, s, r3, 3, 3);
          v8 ww[16];
          for (int s = 0; s < 4; s++)
            for (int r3 = 0; r3 < 4; r3++) {
              const int v = s * 4 + r3;
              SH(im, s, r3) const v8 o = x0u | x0d | x1u | x1d | x2u | x2d | x3u | x3d;
              const v8 w0 = a0[v] | (v8)((o & 16) != 0), w1 = a1[v] | (v8)((o & 1) != 0);
              ww[v] = (w0 & 16) | (w1 & 1);
              const v8 f0 = (v8)((F[v] & 2) != 0), f1 = (v8)((F[v] & 8) != 0);
              known[v] = f0 | f1 | w0;
              T[v] = (f0 & f1) ? spl(0) : f0 ? spl(1) : f1 ? spl(4) : (w0 & 1);
            }
          // Neighbors
          const v8 *sm[4], *al[4];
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
          const v8 *tb[4], *dg[6];
          for (int d = 0; d < 4; d++) tb[d] = j[d] >= 2 ? W.T[e - 2 * str[d]] : zero;
          for (int p = 0; p < 6; p++)
            dg[p] = j[PQ[p][0]] && j[PQ[p][1]] ? W.T[e - str[PQ[p][0]] - str[PQ[p][1]]] : zero;
          const int nx2[5] = {
              (tb[0] != zero) + 2 * (tb[1] != zero), 4 + (tb[2] != zero) + 2 * (tb[3] != zero),
              8 + (dg[0] != zero) + 2 * (dg[5] != zero), 12 + (dg[1] != zero) + 2 * (dg[4] != zero),
              16 + (dg[2] != zero) + 2 * (dg[3] != zero)};
          auto stage = [&](const int st) __attribute__((always_inline)) {
            const int s = STAGES[st];
            const i16 b0[2] = {G.B[st][0][bi], G.B[st][1][bi]};
            // Predict the stage's 64 states, then code them, so that prediction never waits for the coder
            v16 cells[4][2];
            bool open[4];
            v8 pv1 = {}, pv2 = {}, pv3 = {};
            auto flush = [&](const int r3) __attribute__((always_inline)) {
              const int v = s * 4 + r3;
              v8 x = T[v];
              if (open[r3]) {
                S_.step(st, v, (const u16*)cells[r3], known[v], x);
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
              open[r3] = !all1(known[v]);
              if (!open[r3]) {
                if (st < SEQ) flush(r3);
                continue;
              }
              v8 n[6];
              {
                const int k0 = rk[0], k1 = rk[1], k2 = rk[2], k3 = rk[3];
                const v8 up[4] = {at(al[0], s, r3, k0, 0), swz(at(al[1], s, r3, k1, 0), t.sw[k1][0]),
                                  swz(at(al[2], s, r3, k2, 0), t.sw[0][k2]), at(al[3], s, r3, k3, k3)};
                const v8 dn[4] = {
                    at(al[0], s, r3, 4 - k0, 0), swz(at(al[1], s, r3, 4 - k1, 0), t.sw[4 - k1 & 3][0]),
                    swz(at(al[2], s, r3, 4 - k2, 0), t.sw[0][4 - k2 & 3]), at(al[3], s, r3, 4 - k3, 4 - k3)};
                for (int d = 0; d < 4; d++) n[d] = sm[d][v] + up[d] * 2;
                n[4] = dn[0] + dn[1] * 2;
                n[5] = dn[2] + dn[3] * 2;
              }
              const v8 n2[5] = {tb[0][v] + tb[1][v] * 2, tb[2][v] + tb[3][v] * 2, dg[0][v] + dg[5][v] * 2,
                                dg[1][v] + dg[4][v] * 2, dg[2][v] + dg[3][v] * 2};
              v8 ic;
              {
                SH(ww, s, r3) ic = x0u + x0d + x1u + x1d + x2u + x2d + x3u + x3d;
              }
              v8 od[4];
              if (st >= 2) {
                SH(T, s, r3) od[0] = x0u + x0d * 2;
                od[1] = x1u + x1d * 2;
                od[2] = x2u + x2d * 2;
                od[3] = x3u + x3d * 2;
              }
              v8 t2[2], pr;
              if (st & 1) {
                const v8 h = at(T, s, r3, 2, 0);
                t2[0] = h + swz(h, t.sw[2][0]) * 2;
                t2[1] = swz(h, t.sw[0][2]) + at(T, s, r3, 2, 2) * 2;
                // Both quarter turns the same way: total 2, from the earlier stage of the same parity
                const v8 a = at(T16, s, r3, 2, 0), b1 = at(T16, s, r3, 2, 1), b3 = at(T16, s, r3, 2, 3);
                pr = swz(a, t.sw[1][0]) + swz(a, t.sw[3][0]) + swz(a, t.sw[0][1]) + swz(a, t.sw[0][3]) + b1 +
                     b3 + swz(a, t.sw[1][1]) + swz(a, t.sw[3][3]) + swz(b1, t.sw[1][0]) +
                     swz(b3, t.sw[3][0]) + swz(b1, t.sw[0][1]) + swz(b3, t.sw[0][3]);
              }
              // Saturating sums as a balanced tree, for a short dependency chain
              v8 lg[2];
              for (int g = 0; g < 2; g++) {
                v8 tm[40];
                int nt = 0;
                auto add = [&](v8 y) __attribute__((always_inline)) { tm[nt++] = y; };
                add(base[g][v]);
                add((*p3)[g][v]);
                add((*p4)[g][v]);
                add((*p5)[g][v]);
                add(spl((u8)b0[g]));
                for (int k = 0; k < 6; k++) add(swz(t.nb[sl][st][g][nx[k]], n[k]));
                for (int k = 0; k < 5; k++) add(swz(t.x2[sl][st][g][nx2[k]], n2[k]));
                for (int k = 0; k < 4; k++) add(tg[k][g][v]);
                if (st < SEQ) {
                  const v8 a = pv1, b = pv2;
                  add(swz(t.sb[sl][st][g][r3], a + swz(a, t.sw[1][0]) * 2));
                  add(swz(t.sb[sl][st][g][4 + r3], swz(a, t.sw[0][1]) + b * 2));
                  // Farther siblings: for the last group the first is one step ahead, and for the third the
                  // first is two back.  Unused tables are zero
                  const int l = r3 == 3;
                  const v8 ml = spl(l ? 255 : 0), f = (pv3 & ml) | (pv2 & ~ml), u = swz(pv2, t.sw[1][0]),
                           c0 = swz(f, t.sw[l ? 0 : 1][0]) + swz(f, t.sw[l ? 3 : 0][l ? 0 : 1]) * 2,
                           c1 = (swz(f, t.sw[0][3]) + u * 2) & ml;
                  add(swz(t.sb[sl][st][g][8 + r3], c0));
                  add(swz(t.sb[sl][st][g][12 + r3], c1));
                }  // always two terms, so that the sum's tree has a fixed shape
                add(swz(t.im[sl][st][g][0], ic & 15));
                add(swz(t.im[sl][st][g][1], ic >> 4));
                add((v8)((ww[v] & 1) != 0) & spl((u8)G.w3[st][g]));
                if (st >= 2)
                  for (int q = 0; q < 4; q++) add(swz(t.odd[sl][st][g][q], od[q]));
                if (st & 1) {
                  add(swz(t.two[sl][st][g][0], t2[0]));
                  add(swz(t.two[sl][st][g][1], t2[1]));
                  add(swz(t.pairs[sl][st][g][0], pr & 15));
                  add(swz(t.pairs[sl][st][g][1], pr >> 4));
                }
                for (int n = nt; n > 1; n = (n + 1) / 2) {
                  for (int i = 0; i < n / 2; i++) tm[i] = sad(tm[2 * i], tm[2 * i + 1]);
                  if (n & 1) tm[n / 2] = tm[n - 1];
                }
                lg[g] = tm[0];
              }
              // Cells: 64 of 1/4 for the win logit, 32 of 1/2 for the loss logit
              v16* cell = cells[r3];
              const v8 kn = known[v], ca = (lg[0] ^ 128) >> 2, cb = (lg[1] ^ 128) >> 3;
              for (int h = 0; h < 2; h++) {
                const v16 a = h ? whi((vs8)ca) : wlo((vs8)ca), b = h ? whi((vs8)cb) : wlo((vs8)cb),
                          k = h ? whi((vs8)kn) : wlo((vs8)kn);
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
        }
      }
}

// The stream needs 8 readable bytes past end.  A corrupt stream never reads farther: check ok() afterwards
struct Dec {
  bool ok() const {
    // Everything was read, and every lane is back where the encoder began
    for (int l = 0; l < NL; l++)
      if (((const u32*)x)[l] != 65536) return false;
    return p == end;
  }
  v32 x[NL / 4];
  const u8* p;
  const u8* end;
  const u32 (*tab)[2049];
  const Tables& t;
  inline __attribute__((always_inline)) void entry(int) {}
  inline __attribute__((always_inline)) void step(int st, int, const u16* cell, v8 kn, v8& T) {
    const u32* tb = tab[st];
    v32 sy[4];
    for (int h = 0; h < 4; h++) {
      v32& X = x[h & (NL / 4 - 1)];
      const v32 e = {tb[cell[4 * h]], tb[cell[4 * h + 1]], tb[cell[4 * h + 2]], tb[cell[4 * h + 3]]};
      const v32 c1 = e & 0xffff, c2 = e >> 16, s = X & 4095, q = X >> 12, m1 = (v32)(s >= c1),
                m2 = (v32)(s >= c2);
      // All three candidates at once, to keep the chain through the state short.  Renormalization is rare, so
      // branch on it
      const v32 y0 = c1 * q + s, y1 = (c2 - c1) * q + (s - c1), y2 = (4096 - c2) * q + (s - c2),
                y = (y2 & m2) | (~m2 & ((y1 & m1) | (y0 & ~m1)));
      const v32 m = (v32)(y < 65536);
      const int k = mask4(m);
      if (__builtin_expect(k != 0, 0)) {
        v8 w;
        memcpy(&w, p, 8);
        w = swz(__builtin_shufflevector(w, w, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7), t.ren[k]);
        X = (y & ~m) | (((y << 16) | (v32)w) & m);
        p += 2 * t.pop[k];
        p = p < end ? p : end;
      } else
        X = y;
      sy[h] = (~m1 & 4) | (m2 & 1);  // Loss first, then tie, then win
    }
    const v8 a = __builtin_shufflevector((v8)sy[0], (v8)sy[1], 0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16,
                                         20, 24, 28),
             b = __builtin_shufflevector((v8)sy[2], (v8)sy[3], 0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16,
                                         20, 24, 28);
    const v8 r = __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
    T = (T & kn) | (r & ~kn);
  }
};
#undef SH
#undef INL
}  // namespace pentago::blocks
