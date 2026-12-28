// Multidimensional superscore filtering to precondition zlib compression

#include "pentago/data/filter.h"
#include "pentago/base/superscore.h"
#include "pentago/utility/array.h"
namespace pentago {

void interleave(RawArray<Vector<super_t,2>> data) {
  for (auto& s : data)
    s = interleave_super(s);
}

void uninterleave(RawArray<Vector<super_t,2>> data) {
  for (auto& s : data)
    s = uninterleave_super(s);
}

}  // namespace pentago
