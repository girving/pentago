# Block files

Values of all positions with up to 16 stones, for single board lookups by the Cloudflare worker
(`web/worker`). They were converted from the original supertensor files (`pentago/data/supertensor.h`),
whose 8^4 blocks they split into chunks of up to 4^4 entries, each coded by itself with `codec.h`.
They live in the R2 bucket `pentago`, next to a copy of `model.bin`, without which they can't be read.

`convert` makes them, checking that every chunk decodes to the original values before writing it:

    build/release/convert data /some/directory 0 1 2 3
    build/release/convert --credentials metadata gs://pentago-us-central1 r2:<account id>:pentago 16

All integers are little endian. Slice `N` has two files:

**`slice-N.blocks`**: a 64 byte header, then one record per 8^4 block, in any order. A record is the
block's chunks back to back, in C order of their position in the block (`k = 8*k0 + 4*k1 + 2*k2 + k3`,
skipping those outside the section). A chunk is

- a crc32 (4 bytes) of the 8 byte id `N<<56 | block<<4 | k` followed by the payload
- the payload: either `codec.h`'s stream, whose first byte is a table set from 0 to 3, or byte 255 and then
  the values uncompressed, for chunks the codec would expand: 64 bytes per entry, 2 bits per rotation with
  the low bits first, 1 if the side to move wins and 2 if it loses

**`slice-N.index`**: a 64 byte header, then 37 bytes per block:

- the offset of its record in `slice-N.blocks` (5 bytes)
- the sizes in bytes of its 16 possible chunks, crc included (2 bytes each, 0 if there is no such chunk)

Blocks are numbered as in the original index: sections in the order of `descendent_sections`, then blocks
in C order.

**Headers** are a 20 byte magic string (`pentago blocks v1  \n` or `pentago index v2   \n`), the slice
(4 bytes), 8 zero bytes, and the sha256 of `model.bin`.

`codec.h` and `model.bin` are part of the format: changing either makes existing files unreadable.
