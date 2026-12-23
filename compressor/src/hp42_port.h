#ifndef HP42_PORT_H_
#define HP42_PORT_H_
// Slot 42 (project addition, not part of cmix-neif 2.0): three changes of
// Ex-Girlfriend 2.0 by Ryan Landay (2026, GPL-3.0-only,
// https://github.com/rlanday/ex-girlfriend at 3748576), ported as
// compile-time switches.  Every switch defaults to 0, and with every switch 0
// this header generates no code (the program is the unchanged one).
//
//   HP42_BITL_NORESET  EG2 change 5 (its knob BITL_SEQ=0): the BITLSTM
//                      state is no longer zeroed every 1,024 head bits, only
//                      at a weight-set switch (src/bit_head.cpp).
//   HP42_SEM_WIDE      the search half of EG2 change 1: kFlip 15 (16 buckets
//                      read per table), kPre 512 candidates re-ranked,
//                      kDedupLog 10 (src/semantic_cache.h).  Bucket depth
//                      (kM), key ring (kNLog) and history (kWhLog) stay.
//   HP42_SEM_L12       EG2 change 2 (its knob CMX_SEMKEYS=12): a second
//                      SEMCACHE instance keyed on the mixer read of
//                      transformer layer 12 (q 24) of a read row, with its
//                      own seed, projection, SimHash index, key ring and
//                      end stage; one more layer-0 input, one more
//                      final-mixer column, its end stage in series behind
//                      the release one.  Release geometry (or HP42_SEM_WIDE's
//                      search, which both instances share).  Unlike EG2's
//                      generated copies, both instances run the SAME
//                      functions on a state pointer (Predictor::sp_), so the
//                      port adds almost no code and the release functions
//                      keep their PGO profile.  Seed of the instance as EG2's
//                      cache 1: 0x5EC0CAC4E2 ^ 1 * 0x9E3779B97F4A7C15.
#ifndef HP42_BITL_NORESET
#define HP42_BITL_NORESET 0
#endif
#ifndef HP42_SEM_WIDE
#define HP42_SEM_WIDE 0
#endif
#ifndef HP42_SEM_L12
#define HP42_SEM_L12 0
#endif
// HP42_SEM_L12_HALF (with HP42_SEM_L12): the layer-12 instance at half size, key ring 2^23 and 2^17 buckets per
// SimHash table (17 hash bits; about 1.06 GiB instead of 2.05), as slot 43's replay suggested; the release
// instance keeps its geometry.  SemInit / SemByteStart then read the ring size and the hash bits of the
// instance from Predictor::snlog_ / sb_.
#ifndef HP42_SEM_L12_HALF
#define HP42_SEM_L12_HALF 0
#endif
#if HP42_SEM_L12_HALF && !HP42_SEM_L12
#error "HP42_SEM_L12_HALF needs HP42_SEM_L12"
#endif

// HP105_SEM_WIDE_REL (slot 105, project addition): HP42_SEM_WIDE's search (16 buckets per table, re-rank 512) on
// the release instance only; the layer-12 instance keeps the release search (4 buckets, re-rank 128).  The
// constants of semantic_cache.h take the wide values (array sizes); SemByteStart picks the search of the instance
// *sp_ at run time.  The candidate set of the narrow instance is then 2^10 instead of 2^9 slots: it is a set
// (stamped open addressing, insertion in the visiting order), so the selected candidates are the same.
#ifndef HP105_SEM_WIDE_REL
#define HP105_SEM_WIDE_REL 0
#endif
#if HP105_SEM_WIDE_REL && (!HP42_SEM_L12 || HP42_SEM_WIDE)
#error "HP105_SEM_WIDE_REL needs HP42_SEM_L12 and excludes HP42_SEM_WIDE"
#endif

#if HP42_SEM_L12
namespace hp42 {
// the mixer read of layer 12 of the last read row (written by zb_layers in
// src/tf1/opt/model_opt.cpp, read at the next byte start); 192 = D
inline float g_l12key[192];
constexpr int kL12Layer = 12;
constexpr int kL12HalfNLog = 23, kL12HalfB = 17;
constexpr unsigned long long kL12Seed = 0x5EC0CAC4E2ULL ^ 1ULL * 0x9E3779B97F4A7C15ULL;
}  // namespace hp42
#endif

#endif  // HP42_PORT_H_
