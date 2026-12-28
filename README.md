A massively parallel pentago solver
===================================

[![build](https://github.com/girving/pentago/actions/workflows/build.yml/badge.svg)](https://github.com/girving/pentago/actions/workflows/build.yml)

This project implements a strong solution of the board game pentago, which means
that perfect play can be efficiently computed starting from any position.  The
results can be explored at [perfect-pentago.net](https://perfect-pentago.net).  The associated paper
is <a href="https://arxiv.org/abs/1404.0743">Irving 2014, Pentago is a first-player win</a>.

In the quest towards a strong solution, a total of five separate engines were
implemented, three forward tree search engines and two backwards endgame engines.
The final strong solution uses only the backwards engines, but the strongest
forward engine was essential in developing and testing the backwards engines.
Descriptions of the various engines are given below.

The easiest interface to the strong solution is the website at
[perfect-pentago.net](https://perfect-pentago.net), implemented in the `web` directory.  Positions with 15
or fewer stones are looked up in a 645 GB database (all positions with up to 16
stones) by a Cloudflare worker (`web/worker`).  Positions with 16 or more
stones are solved from scratch in the client, using engines compiled to WebAssembly:
cheap provers first for 17 stones, then small-scale backwards engines.

The pentago code is released under a BSD license, and the data set is
released into the public domain for anyone who wants to tinker around: please contact
me if you want access to the raw data!

For background on the complexity of pentago and the applicability of a variety of
solution algorithms, see Niklas Buscher's 2011 thesis
["On Solving Pentago"](http://www.ke.tu-darmstadt.de/lehre/arbeiten/bachelor/2011/Buescher_Niklas.pdf),
which analyzed the game but did not solve it.
<a href="https://arxiv.org/abs/1404.0743">Irving 2014</a> documents the strong solution
in paper form.

### Dependencies

The code is C++, with JavaScript for the website and its backend.  The main dependencies are

* [meson](https://mesonbuild.com): Build system
* zlib, liblzma, libcurl, and libcrypto: System libraries, found with pkg-config
* [mpi](http://en.wikipedia.org/wiki/Message_Passing_Interface): OpenMPI, MPICH2, etc.  Optional.
* [node.js >= 20](https://nodejs.org): To build and test the website
* [wrangler](https://developers.cloudflare.com/workers/wrangler): To deploy the website.  Optional.

Meson downloads a few extra dependencies the first time it runs, at the versions pinned in
`subprojects/*.wrap`.  After that builds work offline.

### Installation

On Mac:

    brew install meson pkgconf xz openssl openmpi node llvm lld

On Ubuntu:

    sudo apt-get install meson pkg-config zlib1g-dev liblzma-dev libcurl4-openssl-dev libssl-dev \
        libopenmpi-dev nodejs clang lld

Then build and test:

    # Build and test C++, the web client, and its backend
    ./setup                       # Configure build/{debug,release}
    meson compile -C build/release
    meson test -C build/release

    # Serve the frontend webpage locally, without the backend
    cd web/client
    ./serve

### Website

The website [perfect-pentago.net](https://perfect-pentago.net) runs entirely on Cloudflare: static
files, plus a worker that looks up positions with 15 or fewer stones in block files
([format](pentago/blocks/format.md)) in Cloudflare's R2 storage.  Everything stays within the free plan's daily
limits except storage, so heavy use makes lookups fail for the rest of the day rather than cost more.  To
deploy both parts:

    cd web/client
    # The first time.  Plain `wrangler login` asks for far more, including billing and email.
    wrangler login --scopes account:read user:read workers_scripts:write workers_routes:write zone:read
    ./deploy

## Algorithm summary

### Forward engines

The first forward engine was a naive alpha-beta tree search code, plus a few pentago
specific optimizations.  Performance was dismal: the code reached only to 4 or 5 ply
(here one ply means the combination of stone placement and quadrant rotation).
The problem was branching factor, which starts out at a frightening 288 possible
first moves (36 empty spots times 8 rotations).

Based on a belief that pentago was likely a tie (wrong!), I modified the solver so
that the second player always reversed the rotation of the first player.  This can't
be any better for the second player, so if the result was a tie the game would be
solved.  Unfortunately, this "simple" solver declared the game to be a first-player
win after 15 moves, providing no information about the real value of the game.

The key to the speed of the simple solver was eliminating the branching factor due
to rotations.  The final forward solver accomplished the same thing without weakening
the second player.  Instead of computing the value of one board at a time, this
"super" solver operated on 256 different rotated version of a given board in parallel
using SSE instructions.  This also allowed the transposition tables to take advantage
of the full 2048 element symmetry group of all global+local transpositions.  With
rotations eliminated, the supersolver managed to compute out to 17 ply, declaring the
game up to that point a tie.  See `pentago/search/superengine.{h,cc}` for the core
algorithm.

Parallelizing the engine would get further, but I still thought the
game was a tie, and no forward engine would reach all the way to move 36.  The similar
games gomoku and renju were solved using threat space search, but it was unclear how
to combine this technique with a rotation abstracted solver.  So much for going forward.

### A massively parallel backward engine

What about backward?  Typically, backward (or retrograde) analyses are used to solve
convergent games, where the number of positions decreases towards the end of the game.
The canonical examples are chess and checkers, where fewer pieces near the end mean
fewer positions.  Pentago is divergent: the number of positions increases exponentially
all the way to ply 24, but the total number of positions is only $3 \times 10^{15}$.

Unfortunately, the computation required 80 TB of memory at peak.  Since the arithmetic
intensity of computing pentago positions is low, shuffling all of this data in
and out of disks would have destroyed performance.  Therefore, the endgame solver was
implemented in-core, parallelized using MPI for use on a supercomputer.
Like the final forward solver, the endgame solver takes advantage of symmetry
by operating on 256 positions at a time and eliminating symmetric positions.  The code
for the massively parallel endgame solver is contained in `pentago/end` and `pentago/mpi`.

This backward engine was sufficient to strongly solve the game, requiring
about four hours of time on 98304 threads of Edison, a Cray supercomputer at NERSC.

Like endgame solvers for other games, the backwards engine starts at the end of the game
and walks backwards towards the beginning, computing the value of each position.  Unlike
previous endgame solvers, nearly all of the data is discarded once it is used, and only
positions with 18 or fewer stones are kept and written to disk.  To my knowledge, this is
the first use of an endgame solver to directly compute an opening book for a nontrivial game.

### A tiny backward engine

Since the massively parallel computation discarded all positions with more than 18 stones,
the game isn't strongly solved unless the missing values can be quickly recomputed.  Before
the massively parallel computation, I tried the forward solver on a variety of 18 stone
positions and got satisfactory performance: the solver was capable of reaching forwards to
the end of the game.  This was naive: random positions are much easier than
interesting positions, and I quickly found interesting positions once I began exploring the
results.  The first time I came across one of these the solve took an hour; I managed to
get it down to 10 minutes, but this was still much too slow for an interactive website.

I thus implemented another backward engine, this one specialized to
traverse only positions downstream of a given root board with 18 or more stones.  In addition to
tackling a much smaller problem than the massively parallel engine, this "midgame" engine
is also much simpler: rotations are abstracted away, so the set of empty positions is
fixed by the root board.  As a perk, we can use parity to operate on only 128 different
rotated positions instead of 256, as rotating the board flips the parity of the local
rotation group.  On my M2 MacBook Air, the midgame engine takes around 3.1 s in C++, and 8.2 s
using WebAssembly for *any* 18 stone position; unlike the forward solver performance does not
vary with the board.  The code for the midgame engine is in `pentago/mid`.

Later, a tiled variant of the midgame engine that keeps only one slice in memory, compressed,
and runs on several threads (`pentago/mid/tiled.h`) brought 17 stone positions within reach of
the browser, in about 250 MB.  Most real 17 stone positions don't even need it: a cascade of
cheap provers (`pentago/cascade`), a rotation-abstracted forward search and a tie prover based
on undoing the opponent's rotations, settles them in well under a second.  The website now
solves 17 stone positions locally, so slice 18 of the database is no longer kept.

A stronger codec for the largest slices (`pentago/mid/predict.h`), which codes values as surprises
relative to a prediction from their neighbors, brought 16 stone positions under 1/2 GB, and the
website now solves those locally too, so slice 17 is no longer kept either.

Together, the database and the midgame engines comprise a strong solution of pentago.
Go to [perfect-pentago.net](https://perfect-pentago.net) to see the results.

### Code structure

The code is organized into the following directories:

* `pentago/utility`: Thread pools, memory allocation, and other non-pentago-specific utilities
* `pentago/base`: Pentago boards, moves, scores, symmetries, counts, etc., used by the various solvers.
* `pentago/search`: Forward search engines
* `pentago/data`: File formats and I/O for the backwards engine
* `pentago/end`: Everything in the backwards engine that doesn't directly touch mpi
* `pentago/mpi`: Everything in the backwards engine that does touch mpi
* `pentago/high`: High level interface used in the website backend
* `pentago/mid`: "Midgame" backward solvers used to complete the strong solution for 17 or more stone boards
* `pentago/cascade`: Cheap provers tried before the midgame solver
* `pentago/blocks`: Compressed block files that the website looks positions up in, and their codec
* `web/worker`: Cloudflare worker that looks positions up in the database
* `web/client`: JavaScript + <a href="https://webassembly.org">wasm</a> client

Most files have summarizing comments at the top, but otherwise documentation is scant.
Email me if you have questions at <irving@naml.us>!

### Data

The total computed database size was 3.7 TB, using custom formats accessible using the code.
[`data/final.txt`](https://github.com/girving/pentago/blob/main/data/final.txt) shows the
list of files and sizes.  Slices 18 (1.95 TB) and 17 (1.48 TB) were dropped
in 2026, once the website solved 17 and then 16 stone positions itself, leaving 873 GB.  The website uses a
copy of the remaining slices in a [new format](pentago/blocks/format.md), which is smaller (645 GB) and
much faster to look single positions up in.
There are three types of files:

* `slice-{0...16}.pentago`: Full data for positions with at most 16 stones
* `sparse-{0...36}.pentago`: A sparse subsample of positions with any number of stones
* `counts-{0...36}.pentago`: Counts of positions that each player wins, at each number of stones

The raw data is freely available on request: please email <irving@naml.us> if you want it.
