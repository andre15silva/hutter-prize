#ifndef FX2_WEIGHTS_ID_H_
#define FX2_WEIGHTS_ID_H_
// Fingerprint of the embedded weight container (project addition, slot 04).
//
// FNV-1a 64 (offset basis 14695981039346656037, prime 1099511628211) over
// every byte of the container file.  WeightsFile::load_compressed stops with
// msg_stop(207) when the file it reads has another fingerprint.  The default
// is the shipped container weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
// (3,744,629 B); a build for another container passes its value, e.g.
//   -DFX_WEIGHTS_FNV=0xb43e4ea3d1f4d4a6ULL
// and puts that container under the shipped file name in compressor/ (the
// name is only a name: its size travels in header.dat / ArchivKopf).
#ifndef FX_WEIGHTS_FNV
#define FX_WEIGHTS_FNV 0xaec368ac6a568632ULL
#endif

#endif
