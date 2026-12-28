// Predictive codec for the largest slices of the tiled midgame solver
//
// Each entry is a 128 bit set over rotation states.  The solver first removes every state it can
// settle on its own (immediate wins, and losses to a reply it can't stop: see facts() in tiled.cc),
// and only the open states left over are coded, in chunks of a few thousand entries.
//
// Four bits predict an open state: its value one entry to the left, one row up, and two entries to
// the left, and whether the opponent threatens five there.  They split the open states into 16
// classes, and a small plan per chunk says what each class predicts and how to code its surprises:
//
//   raw:   too close to call, so each state is one literal bit
//   rare:  mostly predictable, so only the gaps between surprises are stored, counted in states of
//          the group and running on across entries, as Rice codes with one parameter per group
//
// Everything but reading a rare gap and placing its surprise works on all 128 states at once.  This
// takes about 40% of the space of codec.h on hard 16 stone boards, at the same decoding speed.
#pragma once

#include "pentago/utility/simd.h"
#include <cstdint>
namespace pentago {

// Size of the buffer, in words, that coding a chunk of this many entries needs
int predict_words(const int entries);

// Encode a chunk with rows of ncols entries.  x is only read at open states and through its
// neighbors' features, so it must hold the entries' full values.  Returns the number of words used.
int predict_encode(const int entries, const int ncols, const u64x2* open, const u64x2* threat, const u64x2* x,
                   uint32_t* words);

// Decode a chunk into x, setting the states in known.  words must be readable for predict_words(entries).
void predict_decode(const int entries, const int ncols, const u64x2* open, const u64x2* threat, const u64x2* known,
                    const uint32_t* words, u64x2* x);

}  // namespace pentago
