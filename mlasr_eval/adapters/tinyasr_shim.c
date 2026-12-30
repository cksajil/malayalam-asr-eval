/* Thin C wrapper around tinyasr's file-transcription API, for ctypes (see adapters/tinyasr.py).

tinyasr ships as a Rust staticlib (crate-type rlib + staticlib, no cdylib), so ctypes cannot load it
directly. Build a shared object that links the static library:

    cargo build --release --features c-api          # in a tinyasr checkout -> target/release/libtinyasr.a
    cc -shared -fPIC -O2 -I<tinyasr>/include -o libtinyasr_shim.so tinyasr_shim.c \
       <tinyasr>/target/release/libtinyasr.a -lpthread -ldl -lm

The model-loading functions (tinyasr_load_file, tinyasr_lang, tinyasr_set_threads, tinyasr_free, ...) are
exported unchanged from libtinyasr; only the per-clip transcription needs this wrapper, because it has to
drive push / finish / next in one call and copy each returned JSON string before the next call invalidates it.
*/
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tinyasr.h"

/* Transcribe one clip (mono float32, 16 kHz, [-1, 1]).

   Writes every JSON array returned by tinyasr_file_next, one per line, NUL-terminated, into out.
   Each array holds {"text","start","end"} objects in seconds.

   Returns 0 on success, -1 if out is too small (caller retries with a bigger buffer), and -2 if the
   file session could not start (reason in err). */
int mlasr_tinyasr_transcribe(const tinyasr_models *m, const char *lang, uint32_t beam,
                             const float *pcm, size_t n, char *out, size_t out_len,
                             char *err, size_t err_len)
{
    if (out_len == 0) return -1;
    out[0] = 0;
    tinyasr_file *f = tinyasr_file_new(m, lang, beam, err, err_len);
    if (f == NULL) return -2;
    tinyasr_file_push(f, pcm, n);
    tinyasr_file_finish(f);
    size_t used = 0;
    const char *piece;
    while ((piece = tinyasr_file_next(f)) != NULL) {
        size_t len = strlen(piece);
        if (used + len + 2 > out_len) {
            tinyasr_file_free(f);
            out[0] = 0;
            return -1;
        }
        memcpy(out + used, piece, len);
        used += len;
        out[used++] = '\n';
        out[used] = 0;
    }
    tinyasr_file_free(f);
    return 0;
}
