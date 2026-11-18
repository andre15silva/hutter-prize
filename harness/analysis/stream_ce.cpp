// stream_ce: CPU screen of a transformer weight container on slices of the coder stream.
//
// Written for slot 03 of this project against the public interface of the cmix-neif-2.0
// inference engine (src/tf1/opt/model_opt.h, GPL-3.0-only; this file is GPL-3.0-only too).
// Build inside a copy of the entry's source tree (see q2_tools.sbatch).
//
//   stream_ce <weights.c5> <coder_stream.bin> <doclist.txt> [prefix_rows]
//
// doclist.txt: one document per line, "<offset> <length>" in stream bytes, in stream order.
// Every document is run on its own (begin_article) and each byte is scored with the base
// head's probability, given the bytes before it in the document.
// prefix_rows > 0: before a document, the last prefix_rows bytes in front of it in the stream
// are fed unscored (context carried across the document boundary).
//
// THIS IS NOT THE CODER'S CROSS-ENTROPY.  The rows get the fixed order-0 prior of inserted
// rows in place of the PPMd distribution, no match channel (the preceding-token channel is
// fed), and none of the inserted context rows (titles, link context, ...).  Use it only to
// compare weight sets with each other on identical input.
#include "src/tf1/opt/model_opt.h"
#include "src/tf1/tf1_prior0.h"
#include "src/vocab_frozen.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace fx2::opt;

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: stream_ce <weights> <stream> <doclist> [prefix_rows]\n");
    return 2;
  }
  const long prefix = argc > 4 ? std::atol(argv[4]) : 0;
  FILE* f = std::fopen(argv[2], "rb");
  if (!f) { std::perror(argv[2]); return 1; }
  FILE* dl = std::fopen(argv[3], "r");
  if (!dl) { std::perror(argv[3]); return 1; }
  TransformerOpt opt(argv[1], AttnKind::KVI8);
  const uint16_t prior0[208] = PRIOR0_INIT;
  alignas(64) float probs[208];
  // position classes: rows 0..255, 256..1023, 1024..2047, 2048.. of the document
  const long edge[3] = {256, 1024, 2048};
  double bits[4] = {0, 0, 0, 0};
  long cnt[4] = {0, 0, 0, 0};
  long docs = 0, bad = 0;
  long long off, len;
  std::vector<unsigned char> buf;
  while (std::fscanf(dl, "%lld %lld", &off, &len) == 2) {
    long long pre = std::min<long long>(prefix, off);
    buf.resize(size_t(pre + len));
    if (fseeko(f, off - pre, SEEK_SET) != 0 || std::fread(buf.data(), 1, buf.size(), f) != buf.size()) {
      std::fprintf(stderr, "short read at %lld\n", off);
      return 1;
    }
    opt.begin_article();
    for (long long i = 0; i + 1 < (long long)buf.size(); i++) {
      if (!vocab_frozen::InSet(buf[i])) bad++;
      // side channels: the two preceding fed tokens (216 = none), no match
      PaketChannels ch;
      if (i >= 1) ch.prev1 = vocab_frozen::kByteMap[buf[i - 1]];
      if (i >= 2) ch.prev2 = vocab_frozen::kByteMap[buf[i - 2]];
      opt.step(uint8_t(vocab_frozen::kByteMap[buf[i]]), prior0, probs, ch);
      long long p = i + 1 - pre;   // position in the document of the byte being predicted
      if (p < 1) continue;        // prefix rows and the first byte of the document: unscored
      int cls = p < edge[0] ? 0 : (p < edge[1] ? 1 : (p < edge[2] ? 2 : 3));
      float pr = std::max(probs[vocab_frozen::kByteMap[buf[i + 1]]], 1e-12f);
      bits[cls] += -std::log2(pr);
      cnt[cls]++;
    }
    docs++;
  }
  double tb = bits[0] + bits[1] + bits[2] + bits[3];
  long tc = cnt[0] + cnt[1] + cnt[2] + cnt[3];
  std::printf("RESULT weights=%s prefix=%ld docs=%ld scored=%ld bits_per_byte=%.6f bytes_out_of_set=%ld", argv[1], prefix, docs, tc,
              tc ? tb / tc : 0.0, bad);
  const char* nm[4] = {"p0_255", "p256_1023", "p1024_2047", "p2048_up"};
  for (int c = 0; c < 4; c++) std::printf(" %s=%ld:%.6f", nm[c], cnt[c], cnt[c] ? bits[c] / cnt[c] : 0.0);
  std::printf("\n");
  return 0;
}
