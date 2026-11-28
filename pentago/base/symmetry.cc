// Operations involving pentago symmetries

#include "pentago/base/symmetry.h"
#include "pentago/base/hash.h"
#include "pentago/utility/array.h"
#include "pentago/utility/integer_log.h"
#include "pentago/utility/range.h"
#include "pentago/utility/random.h"
namespace pentago {

using std::get;
using std::make_tuple;
using std::min;
using std::swap;
using std::tuple;

const symmetries_t symmetries;

// rotate_quadrants[r][q] is the quadrant moved to q under rotation r
static const uint8_t rotate_quadrants[4][4] = {{0,1,2,3},{1,3,0,2},{3,2,1,0},{2,0,3,1}};

side_t transform_side(symmetry_t s, side_t side) {
  // Decompose into quadrants
  quadrant_t q[4] = {quadrant(side, 0), quadrant(side, 1), quadrant(side, 2), quadrant(side, 3)};
  // Apply local rotations plus global rotations confined to each quadrant
  for (int i=0;i<4;i++)
    switch ((s.global+(s.local>>2*i))&3) {
      case 1: q[i] = rotations[q[i]][0]; break;
      case 2: q[i] = rotations[rotations[q[i]][0]][0]; break;
      case 3: q[i] = rotations[q[i]][1]; break;
    }
  // Move quadrants around according to global rotation
  const int g = s.global&3;
  quadrant_t qr[4] = {q[rotate_quadrants[g][0]],q[rotate_quadrants[g][1]],q[rotate_quadrants[g][2]],q[rotate_quadrants[g][3]]};
  // Reflect if necessary
  if (s.global&4) {
    swap(qr[0],qr[3]);
    for (int i=0;i<4;i++)
      qr[i] = reflections[qr[i]];
  }
  return quadrants(qr[0],qr[1],qr[2],qr[3]);
}

// I don't trust the compiler to figure out that all the branching is shared between sides,
// so this routine is two manually inlined copies of transform_side
board_t transform_board(symmetry_t s, board_t board) {
  // Decompose into quadrants
  const quadrant_t qp[4] = {quadrant(board,0),quadrant(board,1),quadrant(board,2),quadrant(board,3)};
  quadrant_t q[4][2] = {{unpack(qp[0],0),unpack(qp[0],1)},{unpack(qp[1],0),unpack(qp[1],1)},{unpack(qp[2],0),unpack(qp[2],1)},{unpack(qp[3],0),unpack(qp[3],1)}};
  // Apply local rotations plus global rotations confined to each quadrant
  for (int i=0;i<4;i++)
    switch ((s.global+(s.local>>2*i))&3) {
      case 1: q[i][0] = rotations[q[i][0]][0];
              q[i][1] = rotations[q[i][1]][0]; break;
      case 2: q[i][0] = rotations[rotations[q[i][0]][0]][0];
              q[i][1] = rotations[rotations[q[i][1]][0]][0]; break;
      case 3: q[i][0] = rotations[q[i][0]][1];
              q[i][1] = rotations[q[i][1]][1]; break;
    }
  // Move quadrants around according to global rotation
  const int g = s.global&3;
  quadrant_t qr[4][2] = {{q[rotate_quadrants[g][0]][0],q[rotate_quadrants[g][0]][1]},
                         {q[rotate_quadrants[g][1]][0],q[rotate_quadrants[g][1]][1]},
                         {q[rotate_quadrants[g][2]][0],q[rotate_quadrants[g][2]][1]},
                         {q[rotate_quadrants[g][3]][0],q[rotate_quadrants[g][3]][1]}};
  // Reflect if necessary
  if (s.global&4) {
    swap(qr[0][0],qr[3][0]);
    swap(qr[0][1],qr[3][1]);
    for (int i=0;i<4;i++) {
      qr[i][0] = reflections[qr[i][0]];
      qr[i][1] = reflections[qr[i][1]];
    }
  }
  return quadrants(pack(qr[0][0],qr[0][1]),pack(qr[1][0],qr[1][1]),pack(qr[2][0],qr[2][1]),pack(qr[3][0],qr[3][1]));
}

// Specialized transform_board for local-only symmetry (global=0).
// Skips global quadrant swapping and reflection branches.
board_t transform_board(const local_symmetry_t local, const board_t board) {
  if (!local.local) return board;
  const quadrant_t qp[4] = {quadrant(board,0),quadrant(board,1),quadrant(board,2),quadrant(board,3)};
  quadrant_t q[4][2] = {{unpack(qp[0],0),unpack(qp[0],1)},{unpack(qp[1],0),unpack(qp[1],1)},{unpack(qp[2],0),unpack(qp[2],1)},{unpack(qp[3],0),unpack(qp[3],1)}};
  for (int i=0;i<4;i++)
    switch ((local.local>>2*i)&3) {
      case 1: q[i][0] = rotations[q[i][0]][0];
              q[i][1] = rotations[q[i][1]][0]; break;
      case 2: q[i][0] = rotations[rotations[q[i][0]][0]][0];
              q[i][1] = rotations[rotations[q[i][1]][0]][0]; break;
      case 3: q[i][0] = rotations[q[i][0]][1];
              q[i][1] = rotations[q[i][1]][1]; break;
    }
  return quadrants(pack(q[0][0],q[0][1]),pack(q[1][0],q[1][1]),pack(q[2][0],q[2][1]),pack(q[3][0],q[3][1]));
}

tuple<board_t,symmetry_t> superstandardize(board_t board) {
  return superstandardize(unpack(board,0),unpack(board,1));
}

tuple<board_t,symmetry_t> superstandardize(side_t side0, side_t side1) {
  // Decompose into quadrants, and compute all rotated and reflected versions
  quadrant_t versions[4][8]; // indexed by quadrant, reflection, rotation
  for (int i=0;i<4;i++) {
    quadrant_t s[2][8]; // indexed by side, reflection, rotation
    s[0][0] = quadrant(side0,i);
    s[1][0] = quadrant(side1,i);
    for (int j=0;j<2;j++) {
      s[j][1] = rotations[s[j][0]][0];
      s[j][2] = rotations[s[j][1]][0];
      s[j][3] = rotations[s[j][0]][1];
      for (int k=0;k<4;k++)
        s[j][4+k] = reflections[s[j][k]];
    }
    for (int j=0;j<8;j++)
      versions[i][j] = pack(s[0][j],s[1][j]);
  }
  // Find the minimum version of each quadrant, both with and without reflection
  quadrant_t qmin[4][2];
  for (int i=0;i<4;i++) {
    qmin[i][0] = min(min(versions[i][0],versions[i][1]),min(versions[i][2],versions[i][3]));
    qmin[i][1] = min(min(versions[i][4],versions[i][5]),min(versions[i][6],versions[i][7]));
  }
  // Choose global reflection and rotation via lookup table
  #define PLACE(i,r) ((qmin[i][r]>qmin[(i+1)&3][r])+(qmin[i][r]>qmin[(i+2)&3][r])+(qmin[i][r]>qmin[(i+3)&3][r]))
  #define SIGNATURE(r) (PLACE(3*r,r)+4*(PLACE(1,r)+4*(PLACE(2,r)+4*PLACE(3-3*r,r))))
  const int r0 =    superstandardize_table[SIGNATURE(0)],
            r1 = 3&-superstandardize_table[SIGNATURE(1)];
  const board_t b0 = quadrants(qmin[rotate_quadrants[r0][0]][0],qmin[rotate_quadrants[r0][1]][0],
                               qmin[rotate_quadrants[r0][2]][0],qmin[rotate_quadrants[r0][3]][0]),
                b1 = quadrants(qmin[rotate_quadrants[r1][3]][1],qmin[rotate_quadrants[r1][1]][1],
                               qmin[rotate_quadrants[r1][2]][1],qmin[rotate_quadrants[r1][0]][1]),
                bmin = min(b0,b1);
  const bool reflect = b1<b0;
  const int gr = reflect?r1:r0;
  // Determine local rotations
  uint8_t local[4];
  const int o=4*reflect;
  for (int i=0;i<4;i++) {
    const quadrant_t qm = qmin[i][reflect];
    local[i] = ((qm==versions[i][o+0]?0:qm==versions[i][o+1]?1:qm==versions[i][o+2]?2:3)-gr)&3;
  }
  return make_tuple(bmin,symmetry_t(reflect<<2|gr,local[0]|local[1]<<2|local[2]<<4|local[3]<<6));
}

// Cost: about 20 vector ops for the local part, then up to 4 transpositions of 12 ops (or one shuffle for
// (23)), and 12 for a reflection.  A vector op is one instruction with AVX2, two with 128 bit vectors.
super_t transform_super(symmetry_t s, super_t C) {
  // We view C as a subset of the local rotation group L: C(r0,r1,r2,r3) iff (rotation of quadrant i by ri) in C.
  // See the header for more details.

  // First apply the local part: C = C local'.  Rotations of quadrants 0 and 1 move bits within 16 bit
  // lanes, quadrant 2 rotations move them within 64 bit lanes, and quadrant 3 rotations move whole lanes.
  {
    u16x16 x = (u16x16)C.v;
    const int k0 = s.local&3, k1 = 4*(s.local>>2&3), k2 = 16*(s.local>>4&3);
    x = ((x >> k0) & uint16_t(0x1111*(0xf>>k0))) | ((x << ((4-k0)&3)) & uint16_t(0x1111*((0xf<<(4-k0))&0xf)));
    x = (x >> k1) | (x << ((16-k1)&15));
    const u64x4 y = (u64x4)x;
    C.v = (y >> k2) | (y << ((64-k2)&63));
  }
  if (s.local&1<<6) // Low bit of quadrant 3 rotations
    C.v = __builtin_shufflevector(C.v, C.v, 1, 2, 3, 0);
  if (s.local&1<<7) // High bit of quadrant 3 rotations
    C.v = __builtin_shufflevector(C.v, C.v, 2, 3, 0, 1);

  // Define quadrant transposition maps acting on the space of local rotations.  Unfortunately, if we want to be
  // as efficient as possible, we need all (4 choose 2) = 6 transpositions.  In particular, while it is possible
  // to represent any permutation as a product of adjacent transpositions only, such representations are often
  // much longer (e.g., (03) = (01)(12)(23)(12)(01)).

  // (01), (12), and (02) are easy, since they act independently on each 64-bit chunk.  Except for the constants,
  // the code follows http://alaska-kamtchatka.blogspot.com/2011/09/4-matrix-transposition.html.
  // LOW_TRANSPOSE(i,j) transposes quadrants i and j where i,j < 3.
  #define BIT(i) ((uint64_t)1<<(i))
  #define LOW_TRANSPOSE(i,j) ({ /* 12 ops */ \
    const int ii = 1<<2*i, jj = 1<<2*j, kk = 1<<2*(3-i-j), sh = jj-ii; \
    const uint64_t other = 1|BIT(kk)|BIT(2*kk)|BIT(3*kk); \
    auto t = (C.v^C.v>>sh)&(other*(BIT(ii)|BIT(3*ii)|BIT(ii+2*jj)|BIT(3*ii+2*jj))); \
    C.v ^= t^t<<sh; \
    t = (C.v^C.v>>2*sh)&(other*(BIT(2*ii)|BIT(3*ii)|BIT(2*ii+jj)|BIT(3*ii+jj))); \
    C.v ^= t^t<<2*sh; })

  // Transposing quadrants 2 and 3 is analogous, but operates on 16 bit chunks instead of single bits: it
  // transposes the 4x4 matrix of 16 bit chunks (lanes by chunks within them), a single shuffle.
  #define TRANSPOSE_23() ({ \
    const u16x16 x = (u16x16)C.v; \
    C.v = (u64x4)__builtin_shufflevector(x, x, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15); })

  // Hmm.  Transpositions (03) and (13) are extremely nasty, since they cross 64-bit and 128-bit chunks and also involve non-byte-aligned
  // shifts, for which there are no available 64-bit crossing instructions.  Therefore, at the cost of longer products of transpositions,
  // we'll confine ourselves to (01),(02),(12),(23) for now.

  // Armed with the above transpositions, we can now form the conjugate s.global C s.global' by expanding s.global into transpositions
  // and an optional per-quadrant reflection.  See `dihedral` for computation of the minimal sequence of transpositions required to build
  // up each element.  First, we conjugate by the quadrant interchange part of the map.
  #define T(i,j) (j==3?3:(j*(j-1)/2+i))
  static const uint8_t offsets[] = {0,0,3,7,10,13,17,18,20};
  static const uint8_t transpositions[] = { // Here r = global rotate left by 90, s = reflect about x = y line
    /* nothing */                // e    = ()
    T(0,1),T(0,2),T(2,3),        // r    = (01)(02)(23)
    T(0,2),T(0,1),T(2,3),T(0,2), // r^2  = (02)(01)(23)(02) // 3*24+18 = 90 ops
    T(2,3),T(0,2),T(0,1),        // r^3  = (23)(02)(01)
    T(0,2),T(2,3),T(0,2),        // s    = (02)(23)(02)
    T(0,2),T(1,2),T(2,3),T(1,2), // sr   = (02)(12)(23)(12)
    T(1,2),                      // sr^2 = (12)
    T(0,1),T(2,3) };             // sr^3 = (01)(23)
  // Apply transpositions in reverse order
  for (int i=offsets[s.global+1]-1;i>=offsets[s.global];i--)
    switch (transpositions[i]) {
      case T(0,1): LOW_TRANSPOSE(0,1); break;
      case T(0,2): LOW_TRANSPOSE(0,2); break;
      case T(1,2): LOW_TRANSPOSE(1,2); break;
      case T(2,3): TRANSPOSE_23(); break;
    }

  // Finally, if necessary, we conjugate by the quadrant-local reflection map, which amounts to applying the
  // negation isomorphism to each direct product term in Z_4^4.  40 ops.
  if (s.global&4) {
    u16x16 x = (u16x16)C.v;
    // Negate quadrant 0 rotations
    auto t = (x^x>>2)&0x2222;
    x ^= t^t<<2;
    // Negate quadrant 1 rotations
    t = (x^x>>2*4)&0x00f0;
    x ^= t^t<<2*4;
    // Negate quadrant 2 rotations
    u64x4 y = (u64x4)x;
    const auto u = (y^y>>2*16)&0xffff0000;
    y ^= u^u<<2*16;
    // Negate quadrant 3 rotations, by swapping lanes 1 and 3
    C.v = __builtin_shufflevector(y, y, 0, 3, 2, 1);
  }

  // Whew.
  return C;
}

// Different from hash_board, since it used to be geode's 64->32 bit hash
// and the mpi regression tests require exact matching.
static int meaningless_hash(uint64_t key) {
  key = (~key) + (key << 18);
  key = key ^ (key >> 31);
  key = key * 21;
  key = key ^ (key >> 11);
  key = key + (key << 6);
  key = key ^ (key >> 22);
  return int(key);
}

// A meaningless function invariant to global board transformations
bool meaningless(const board_t board, const uint64_t salt) {
  bool result = 0;
  for (const int g : range(8))
    result ^= meaningless_hash(transform_board(symmetry_t(g, 0), board) ^ salt) & 1;
  return result;
}

super_t super_meaningless(const board_t board, const uint64_t salt) {
  super_t result = 0;
  for (const int r : range(256))
    if (meaningless(transform_board(symmetry_t(0, r), board), salt))
      result |= super_t::singleton(r);
  return result;
}

symmetry_t random_symmetry(Random& random) {
  const int g = random.uniform<int>(0,symmetries.size());
  return symmetry_t(g>>8,g&255);
}

ostream& operator<<(ostream& output, symmetry_t s) {
  return output<<tfm::format("(%d,%d,%d=%d%d%d%d)",s.global>>2,s.global&3,s.local,s.local&3,s.local>>2&3,s.local>>4&3,s.local>>6);
}

ostream& operator<<(ostream& output, local_symmetry_t s) {
  return output<<tfm::format("(%d=%d%d%d%d)",s.local,s.local&3,s.local>>2&3,s.local>>4&3,s.local>>6);
}

}  // namespace pentago
