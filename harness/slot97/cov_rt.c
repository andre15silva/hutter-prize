/* Slot 97 (b): first-entry function coverage for builds with -finstrument-functions-after-inlining.
 * Every out-of-line function of the linked image calls __cyg_profile_func_enter at entry (after inlining, so the
 * functions are exactly those of the release image).  The first entry of each address appends the 8-byte address
 * to $HP97_COV_OUT (O_APPEND: the helper processes of the same run add to the same file).  Not instrumented itself. */
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
extern char __executable_start[];
static unsigned char seen[1u << 21];   /* 16 Mi addresses above __executable_start */
static int fd = -2;
__attribute__((no_instrument_function)) void __cyg_profile_func_enter(void* fn, void* site) {
  (void)site;
  const uintptr_t o = (uintptr_t)fn - (uintptr_t)__executable_start;
  if (o >= (sizeof seen) * 8u) return;
  if (seen[o >> 3] & (1u << (o & 7))) return;
  seen[o >> 3] |= (unsigned char)(1u << (o & 7));
  if (fd == -2) {
    const char* p = getenv("HP97_COV_OUT");
    fd = p ? open(p, O_WRONLY | O_CREAT | O_APPEND, 0644) : -1;
  }
  if (fd >= 0) {
    const uint64_t a = (uint64_t)(uintptr_t)fn;
    ssize_t w = write(fd, &a, 8);
    (void)w;
  }
}
__attribute__((no_instrument_function)) void __cyg_profile_func_exit(void* fn, void* site) { (void)fn; (void)site; }
