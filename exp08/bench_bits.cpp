// bench_bits.cpp - slot 08: per-row transformer probability of the actual next token (shipped engine, real fed rows
// with PPMd priors, blocks of 8 read rows = bit-identical to single rows). Output: float32 p per row (-1 when the
// next row is not the next stream byte).   usage: bench_bits WEIGHTS ROWS NROWS OUT
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include "../compressor/src/tf1/opt/model_opt.h"
using fx2::opt::TransformerOpt;
using fx2::PaketChannels;
struct Row { uint8_t tok, p1, p2, mb, mc, fl, pad0, pad1; uint16_t prior[208]; };
int main(int argc, char** argv) {
  FILE* f = std::fopen(argv[2], "rb");
  long N = std::atol(argv[3]);
  std::vector<Row> rows(N);
  N = std::fread(rows.data(), sizeof(Row), N, f); std::fclose(f);
  std::vector<PaketChannels> pk(N); std::vector<uint8_t> tok(N); std::vector<uint16_t> pri(size_t(N) * 208);
  for (long i = 0; i < N; i++) {
    pk[i].prev1 = rows[i].p1; pk[i].prev2 = rows[i].p2; pk[i].match_byte = rows[i].mb; pk[i].match_class = rows[i].mc;
    tok[i] = rows[i].tok; std::memcpy(&pri[size_t(i) * 208], rows[i].prior, 416);
  }
  TransformerOpt tf(argv[1], fx2::opt::AttnKind::KVI8);
  std::vector<float> probs(size_t(16) * 208), outp(N, -1.0f);
  long i = 0;
  while (i < N) {
    if (i == 0 || ((rows[i].fl >> 2) & 1)) tf.begin_article(0);
    int n = 1;
    while (n < 8 && i + n < N && !((rows[i + n].fl >> 2) & 1)) n++;
    tf.bench_block(n, &tok[i], &pri[size_t(i) * 208], &pk[i], probs.data());
    for (int j = 0; j < n; j++) {
      long r = i + j;
      // target = next row's token if the next row is a stream row of the same document
      if (r + 1 < N && !(rows[r].fl & 1) && !(rows[r + 1].fl & 1) && !((rows[r + 1].fl >> 2) & 1))
        outp[r] = probs[size_t(j) * 208 + tok[r + 1]];
    }
    i += n;
  }
  FILE* o = std::fopen(argv[4], "wb"); std::fwrite(outp.data(), 4, N, o); std::fclose(o);
  return 0;
}
