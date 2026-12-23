# transcribe-rs — contexto para portar una familia

Port de `transcribe.cpp` (C++ → Rust puro, tensores de forja). El workspace vive en
`~/proyectos/transcribe-rs`; el C++ original en `/tmp/transcribe.cpp`.

## Tu tarea
Portar UNA o MÁS familias: reemplazar el stub de su módulo en
`crates/transcribe-models/src/<familia>.rs` por la implementación completa,
leyendo el C++ correspondiente en `/tmp/transcribe.cpp/src/arch/<familia>/`.
Reglas:
- **Sin stubs, sin código muerto**: nada de `todo!()`, `unimplemented!()`,
  "port pendiente", ni funciones que nadie llama. Cada rama del C++ se porta.
- Mantén el contrato del stub: struct `<Nombre><B: Backend>`,
  `<Nombre>::load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError>`,
  `impl Session` (`arch()` + `run()`), y sobreescribe `supports()` según el
  catálogo. Familias streaming (`moonshine_streaming`, `voxtral_realtime`,
  parakeet multitalker) además implementan `impl StreamSession`
  (`feed`/`flush`).
- Portar bottom-up leyendo el C++ pieza por pieza: pesos/tensor names
  (`weights.cpp`/`weights.h`), encoder, decoder, run loop. Copia constantes y
  casos borde literalmente.
- Los nombres de tensores GGUF y las claves de metadata (`<arch>.n_layers`,
  `<arch>.d_model`, ...) salen del C++ — no los inventes.
- **Trabaja en tu propia copia**: `cp -r ~/proyectos/transcribe-rs <tu-scratch>/ws` y
  compila ahí (`source ~/.cargo/env && cargo check --workspace`). Al final
  deja los módulos terminados en tu copia y reporting las rutas.
- Añade tests unitarios donde el C++ tiene asserts o invariantes fáciles
  (sizes, dequant, decoding greedy pequeño). `cargo test --workspace` antes
  de terminar.
- Verificación e2e recomendada si hay modelo pequeño: descargar GGUF de HF
  y transcribir `/tmp/transcribe.cpp/samples/fleurs-en.wav` (o el idioma
  aplicable: fleurs-es.wav, fleurs-de.wav, ...). Patrón:
  `curl -L -o /tmp/m.gguf https://huggingface.co/<published_repo>/resolve/main/<file>`
  (los `published_repo` y archivos están en `/tmp/transcribe.cpp/catalog/<modelo>.json`).
  Luego `cargo run -p transcribe-cli -- -m /tmp/m.gguf --cpu <wav>`.
  Si el modelo es grande (1B+), usa `--cpu` y acepta lentitud; con `--gpu`
  (Radeon 880M, Vulkan) prueba que al menos carga y da un paso.

## API del core (ya portada, NO la modifiques salvo necesidad)
- `crates/transcribe-core/src/gguf.rs`: `GgufFile::open`, `get_str/get_u32/
  get_u64/get_i32/get_f32/get_bool/get_string_array/get_uint_array`,
  `require_str`, `tensor(name) -> Option<&TensorInfo>`, `tensor_bytes`,
  `load_f32(name) -> Result<Vec<f32>>` (dequantiza F32/F16/BF16/Q4_0/Q4_1/
  Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K), `load_matrix(name) ->
  Result<(Vec<f32>, rows, cols)>`, `load_q4_blocks(name)` (Q4_0/Q4_1/Q4_K
  empaquetados para los kernels enteros), `override_tensor_f32` (sustituye un
  tensor en memoria; lo usa LoRA) y `GgufWriter` (escribe GGUF v3).
- `src/lora.rs`: `LoraAdapter` (lee GGUF y PEFT safetensors, `save`),
  `LoraPair::{delta, from_delta}` (SVD aleatorizada), `GgufFile::apply_lora`
  (F32: fusiona) y `apply_lora_unmerged` (cuantizados/half: pares pendientes;
  `FastLinear::Cpu` los ejecuta como `HostLora` junto al kernel entero).
- `transcribe-models/src/lora_train.rs`: `train_lora` (despacho por arch,
  `TRAINABLE`), `LoraModel` (linears + loss), `PromptFamily` (familias sobre
  `Qwen3Decoder`: piezas de prompt + targets), `target_xent` (CE),
  `ctc_loss`/`ctc_nll_grad` (alfa-beta en host, sustituto `sum(logits*G)+c`),
  `transducer_enc_grad` (TDT/RNNT sobre joint host congelado) y
  `host_loss_surrogate`. `TRANSCRIBE_LORA_CHECK=1` compara targets con la
  salida greedy del modelo (sus propias transcripciones deben dar 0 fallos).
- `src/stream.rs`: `Streamer` (texto confirmado + tentativo) para cualquier
  `Session`; usa `Session::native_stream()` si el modelo hace streaming propio.
- `src/prompting.rs` (`terms`, `fit_terms_and_context`, `check_plain_text`) y
  `src/phrase_boost.rs` (Aho-Corasick para decoders greedy): vocabulario y
  prompts compartidos entre familias.
- `src/session.rs`: `RunParams` (task/language/prompt/timestamps/max_tokens/
  temperature/suppress_blank/pad_to_seconds/prefix/condition_on_prev/
  phrases/spec_drafts/abort/pnc/itn/diarize/target_language/
  keep_special_tags/transcript_style/whisper), `Task{Transcribe,Translate,
  Instruct}`, `TimestampKind{None,Auto,Segment,Word,Token}`,
  `Transcript{text,raw_text,segments,tokens,language,tokens_per_second,
  decode_secs}`, `Token{id,text,start,end,p,seg_index,word_index}`,
  `Segment{start,end,text,words,speaker}` (speaker 1-based: `S01`,
  `Speaker 1`), `Word{start,end,text}`, `SessionError{Gguf,UnknownArch,
  Unsupported,Aborted(partial),Other}`, trait `Session{arch,run,run_batch,
  supports,native_stream,configure_stream,set_diarize_preset,
  whisper_chunk_traces,...}`, trait `StreamSession{feed,flush,append_only}`,
  `StreamExt` (knobs por familia),
  `Feature{Pnc,Itn,Diarization,Timestamps,Prompting,Streaming,Vocabulary,
  Instruct,Prefix}` (declara en `supports()` lo que tu familia honra: la CLI
  avisa o falla según eso),
  `stamp_result(f, n_tokens)`.
- `src/backend.rs`: trait `Backend` y sus tipos `Cpu`, `Gpu`, `Autodiff<B>`;
  `B::Host` es el backend de los decoders autoregresivos (siempre CPU);
  `BackendKind`, `list_devices`, `pick_backend`.
- `src/tensor/`: `Tensor<B, D>` sobre forja. `permute`, `slice`, `transpose`...
  solo cambian strides (menos en `Autodiff`); `host()` da el slice y los
  strides en CPU, `forja()` el tensor de forja, `to_host()` lo baja de la GPU.
  `tensor::wgsl` lanza kernels WGSL propios (`elementwise`, `norm_rows`).
- `src/fbank.rs`: frontends mel (NeMo/Whisper/Voxtral/SpeechBrain) y fbank
  Kaldi ya portados — usa lo que exista ahí, no re-implementes.
- `src/tokenizer.rs`: BPE byte-level, SentencePiece, charwise; pretokenizers
  con regex (qwen2, GPT-2...). Reutilízalos.
- `src/audio.rs`: `Audio::load_16k_mono` (symphonia: wav/mp3/ogg/flac/aac/m4a).

- `transcribe-models/src/lib.rs`: `SampleRng` + `sample_f32` (temperatura,
  determinista; úsalo en todo decoder AR en vez de argmax) y `draft_ngram`
  (drafting especulativo). Familia encoder+LLM nueva: copia `omniasr.rs`
  (encoder ajeno + proyector + `Qwen3Decoder`, `decode_prepared`, `PromptFamily`
  para LoRA, `DecVariant::sample_vocab` para tokens de control no muestreables). Los decoders AR deben sondear `params.aborted()`
  entre pasos y devolver resultados parciales con `partial(..)`; si la familia
  es autoregresiva, implementa `run_batch` en lockstep.

## Pitfalls conocidos
- En GPU cada operación es un dispatch: no hay fusión automática. Una cadena
  de operaciones elemento a elemento en un bucle caliente merece un kernel
  (`gpu.rs`, `tensor::wgsl`). Un decoder token a token en GPU sale 5-10x más
  lento que en CPU: usa `B::Host`.
- Constructores genéricos en el registry necesitan `Family::<B>::load(..)`.
- Regex con lookahead (`\s+(?!\S)`) necesita `fancy-regex`; `regex` la rechaza.
- FFT con threads: cada thread su chunk de salida (`iter_mut().zip(ranges)`
  dentro de `thread::scope`), merge después.
- Porta TODAS las ramas de cada función C++ (hay caminos fp32 y fp64; portar
  una compila pero panica con la config de la otra familia).
- Rederiva los sizes del C++ (`n_mels + 2` mel edges; buffer FFT complej
  interleaved = 2*n). Tests unitarios pequeños los cazan.
- symphonia: sin `track_by_id`; clona `track.codec_params` antes del loop de
  packets; `SignalSpec` usa `rate`/`channels`.
- Piping de cargo por grep/tail esconde el exit status: lee las líneas
  `test result:`.
- KV cache: los decoders autoregresivos llevan cache por capas;
  usa `Tensor` apilado `[layers, ...]` o cache por paso —
  mira cómo lo hace el C++ (`decoder.cpp`) y elige lo más simple que funcione
  en ambos backends. Rendimiento > corrección aquí.

## Registry
`crates/transcribe-models/src/lib.rs` despacha por `general.architecture`.
Tu familia ya tiene su entrada; no la toques salvo que cambies el nombre del
struct.

## Entrega (formato de tu resumen final)
1. Qué familias portaste y rutas de los archivos.
2. `cargo check`/`cargo test --workspace`: resultado real (líneas `test result:`).
3. E2E: modelo usado, comando, salida (primeros caracteres del texto) o por
   qué se saltó.
4. Decisiones y desviaciones respecto al C++ (y por qué).
5. Pendientes que necesite el integrador (helpers de core, CLI, docs).

## Rendimiento: lo que ya existe (no lo reinventes)
- `fast_linear.rs`: `FastLinear` (CPU: pesos en host con Rayon y AVX2/AVX-512:
  F16/F32, Q4_0/Q4_1/Q4_K y Q5_0/Q5_1/Q5_K como `HostW::Q4` (plano del 5º
  bit en `Q4Blocks::hi`), Q6_K y Q8_0 nativos en `quant_cpu.rs`; GPU: pesos
  contiguos en el dispositivo). Cárgalo con `FastLinear::load`;
  `forward_host` para pasos de decoder. Embeddings: `EmbeddingTable` (tabla en
  la precisión del GGUF) o `FastLinear::host_row` si están atados al `lm_head`.
- `gguf.rs`: `load_quant` → `QuantBlocks` (layout de los kernels enteros);
  `load_f32`/`load_quant`/`load_f16` liberan las páginas del tensor del mmap
  (`madvise(MADV_DONTNEED)`) una vez convertido: el RSS no carga el archivo
  entero además de la copia.
- `fast_ops.rs`: `matmul`, `mm`/`mm_scaled`, `softmax`, `gelu`, `attention_heads`
  (atención fusionada), `conv2d_host`; `gpu.rs`: productos (con sesgo) y
  atención en WGSL. Los decoders autoregresivos corren en host aunque el
  encoder vaya en GPU (`host_vec`, `with_host_slice`).
- Variables de entorno de A/B: `TRANSCRIBE_NO_AVX512`,
  `TRANSCRIBE_TIMINGS=1`, `TRANSCRIBE_TENSOR_CACHE_MB=512`,
  `TRANSCRIBE_GPU_CONV=direct`, `TRANSCRIBE_ATTENTION=split`,
  `TRANSCRIBE_MALLOC=default`, `TRANSCRIBE_QUANT_EXACT=1` (alias
  `TRANSCRIBE_Q4_EXACT`: todo peso cuantizado en f32, sin activaciones
  enteras: coincide con la ruta GPU), `TRANSCRIBE_QUANT_WIDEN=q6_k,q8_0`
  (solo esos tipos a f16; bisecta qué kernel mueve un resultado),
  `TRANSCRIBE_KEEP_MAPPED=1` (no liberar páginas del mmap).
- Verificación: compara siempre contra el binario release de transcribe.cpp en
  clips cortos Y largos (>30 s); `product-names.wav`, `death.wav`,
  `cj-swimming-drop.wav` destaparon bugs que los clips cortos no.
