/* End-to-end C client of libtranscribe: compiled against the shipped
 * transcribe.h, it loads a model, runs a clip and reads every result kind
 * through the public ABI. Usage: smoke MODEL.gguf CLIP.wav (16 kHz mono
 * float32 or s16 WAV). Exit 0 on success; prints what it read. */
#include "transcribe.h"
#include "transcribe/diarize.h"
#include "transcribe/sortformer.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, ...)                         \
    do {                                         \
        if (!(cond)) {                           \
            fprintf(stderr, "FAIL: " __VA_ARGS__); \
            fputc('\n', stderr);                 \
            return 1;                            \
        }                                        \
    } while (0)

/* Minimal RIFF reader: PCM16 or IEEE float32, mono, 16 kHz. */
static float * read_wav(const char * path, int * n_out) {
    FILE * f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) || memcmp(hdr + 8, "WAVE", 4)) { fclose(f); return NULL; }
    int fmt = 0, bits = 0;
    for (;;) {
        unsigned char ch[8];
        if (fread(ch, 1, 8, f) != 8) { fclose(f); return NULL; }
        unsigned len = ch[4] | ch[5] << 8 | ch[6] << 16 | (unsigned) ch[7] << 24;
        if (!memcmp(ch, "fmt ", 4)) {
            unsigned char b[64];
            if (len > sizeof b || fread(b, 1, len, f) != len) { fclose(f); return NULL; }
            fmt = b[0] | b[1] << 8;
            bits = b[14] | b[15] << 8;
        } else if (!memcmp(ch, "data", 4)) {
            unsigned char * raw = malloc(len);
            if (!raw || fread(raw, 1, len, f) != len) { fclose(f); free(raw); return NULL; }
            fclose(f);
            int n = (int) (len / (bits / 8));
            float * pcm = malloc(sizeof(float) * (size_t) n);
            for (int i = 0; i < n; i++) {
                if (fmt == 3 && bits == 32) memcpy(&pcm[i], raw + 4 * i, 4);
                else pcm[i] = (short) (raw[2 * i] | raw[2 * i + 1] << 8) / 32768.0f;
            }
            free(raw);
            *n_out = n;
            return pcm;
        } else {
            fseek(f, len + (len & 1), SEEK_CUR);
        }
    }
}

static int n_logs = 0;
static void on_log(transcribe_log_level level, const char * msg, void * ud) {
    (void) level;
    (void) ud;
    if (msg && *msg) n_logs++;
}

int main(int argc, char ** argv) {
    CHECK(argc == 3, "usage: smoke MODEL.gguf CLIP.wav");
    transcribe_log_set(on_log, NULL);

    struct transcribe_backend_init_params bp;
    transcribe_backend_init_params_init(&bp);
    bp.allowed_backends = TRANSCRIBE_BACKEND_MASK_CPU;
    CHECK(transcribe_init_backends_ex(&bp) == TRANSCRIBE_OK, "init_backends_ex");
    CHECK((transcribe_allowed_backends() & TRANSCRIBE_BACKEND_MASK_VULKAN) == 0, "mask must exclude vulkan");
    bp.allowed_backends = TRANSCRIBE_BACKEND_MASK_ALL;
    CHECK(transcribe_init_backends_ex(&bp) == TRANSCRIBE_ERR_BACKEND, "a different mask after the first must fail");
    CHECK(transcribe_device_count() >= 1, "no device");

    int n = 0;
    float * pcm = read_wav(argv[2], &n);
    CHECK(pcm && n > 0, "cannot read %s", argv[2]);

    struct transcribe_model * model = NULL;
    struct transcribe_model_load_params lp;
    transcribe_model_load_params_init(&lp);
    lp.backend = TRANSCRIBE_BACKEND_CPU;
    CHECK(transcribe_model_load_file(argv[1], &lp, &model) == TRANSCRIBE_OK, "load %s", argv[1]);
    printf("arch=%s variant=%s name=%s\n", transcribe_model_arch_string(model), transcribe_model_variant_string(model),
           transcribe_model_meta_val_str(model, "general.name"));
    CHECK(strcmp(transcribe_model_meta_val_str(model, "no.such.key"), "") == 0, "absent meta key must be \"\"");

    int32_t toks[64];
    int nt = transcribe_tokenize(model, "hello world", toks, 64);
    printf("tokenize(\"hello world\") = %d tokens\n", nt);
    CHECK(nt != INT_MIN && nt > 0, "tokenize");
    CHECK(transcribe_tokenize(model, "hello world", toks, 0) == -nt, "short buffer must return -needed");

    struct transcribe_session * s = NULL;
    struct transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    CHECK(transcribe_session_init(model, &sp, &s) == TRANSCRIBE_OK, "session_init");

    struct transcribe_session_limits lim;
    transcribe_session_limits_init(&lim);
    CHECK(transcribe_session_get_limits(s, &lim) == TRANSCRIBE_OK, "get_limits");
    printf("effective_n_ctx=%d\n", lim.effective_n_ctx);

    struct transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.timestamps = TRANSCRIBE_TIMESTAMPS_WORD;
    CHECK(transcribe_run(s, pcm, n, &rp) == TRANSCRIBE_OK, "run");
    printf("text: %s\n", transcribe_full_text(s));
    CHECK(strlen(transcribe_full_text(s)) > 0, "empty text");
    printf("segments=%d words=%d speakers=%d\n", transcribe_n_segments(s), transcribe_n_words(s), transcribe_n_speaker_segments(s));

    /* Out-of-range rows: OK with the struct left zeroed (transcribe.h). */
    struct transcribe_segment seg;
    transcribe_segment_init(&seg);
    CHECK(transcribe_get_segment(s, 9999, &seg) == TRANSCRIBE_OK && seg.text == NULL, "out-of-range segment");
    CHECK(transcribe_get_segment(s, 0, NULL) == TRANSCRIBE_ERR_INVALID_ARG, "NULL out");
    if (transcribe_n_segments(s) > 0) {
        CHECK(transcribe_get_segment(s, 0, &seg) == TRANSCRIBE_OK && seg.text, "segment 0");
        CHECK(seg.speaker_id == 0, "no diarization: speaker_id must be 0, got %d", seg.speaker_id);
    }
    struct transcribe_speaker_segment ss;
    transcribe_speaker_segment_init(&ss);
    CHECK(transcribe_get_speaker_segment(s, 0, &ss) == TRANSCRIBE_OK && ss.speaker_id == 0, "speaker row absent");

    struct transcribe_timings t;
    transcribe_timings_init(&t);
    CHECK(transcribe_get_timings(s, &t) == TRANSCRIBE_OK && t.decode_ms > 0, "timings");
    transcribe_print_timings(s);
    CHECK(n_logs > 0, "print_timings must go through the log callback");
    transcribe_reset_timings(s);
    transcribe_get_timings(s, &t);
    CHECK(t.decode_ms == 0, "reset_timings");

    /* Batch of two: per-utterance timings. */
    const float * clips[2] = { pcm, pcm };
    int lens[2] = { n, n };
    CHECK(transcribe_run_batch(s, clips, lens, 2, &rp) == TRANSCRIBE_OK, "run_batch");
    CHECK(transcribe_batch_get_timings(s, 1, &t) == TRANSCRIBE_OK && t.decode_ms > 0, "batch timings");
    CHECK(transcribe_batch_get_timings(s, 2, &t) == TRANSCRIBE_ERR_INVALID_ARG, "batch timings range");
    CHECK(strcmp(transcribe_batch_full_text(s, 0), transcribe_full_text(s)) == 0, "batch text == single text");

    struct transcribe_sortformer_diarize_ext ext;
    transcribe_sortformer_diarize_ext_init(&ext);
    CHECK(ext.ext.kind == TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE && ext.preset == TRANSCRIBE_SORTFORMER_PRESET_DEFAULT, "sortformer ext init");

    transcribe_session_free(s);
    transcribe_model_free(model);
    free(pcm);
    printf("OK\n");
    return 0;
}
