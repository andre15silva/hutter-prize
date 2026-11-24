
#ifndef MIXER_LR_H_
#define MIXER_LR_H_

namespace mixer_lr {

inline int g_layer = 0;

inline float Gain(int layer) {
#ifndef FX36_MXG_PM
  return (float)(layer == 1 ? (5000) : (2200)) * 0.001f;
#else
  return (float)(layer == 1 ? (5000) : (2200)) * 0.001f * ((float)(FX36_MXG_PM) * 0.001f);
#endif
}

}  // namespace mixer_lr

#endif
