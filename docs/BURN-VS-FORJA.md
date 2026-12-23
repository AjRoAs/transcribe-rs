# transcribe-rs: Burn frente a forja

Milisegundos por inferencia, sin la carga del modelo: el mejor valor de 2 o 3 rondas alternadas, cada una con entre 1 y 4 repeticiones. Ryzen de 20 hilos y Radeon 880M (Vulkan). `forja/Burn` por debajo de 1 es más rápido con forja.

## CPU

| Modelo | Audio | Burn | forja | forja/Burn | Texto |
|---|---|---:|---:|---:|---|
| canary-180m-flash-F16 | 5 s | 209 | 212 | 1.01 | igual |
| canary-180m-flash-F16 | 11 s | 342 | 309 | 0.90 | igual |
| canary-180m-flash-F16 | 35 s | 1779 | 1401 | 0.79 | igual |
| canary-1b-v2-Q8_0 | 5 s | 431 | 418 | 0.97 | igual |
| canary-1b-v2-Q8_0 | 11 s | 725 | 652 | 0.90 | igual |
| canary-1b-v2-Q8_0 | 35 s | 2859 | 2339 | 0.82 | igual |
| canary-qwen-2.5b-Q8_0 | 5 s | 1105 | 1116 | 1.01 | igual |
| canary-qwen-2.5b-Q8_0 | 11 s | 1747 | 1667 | 0.95 | igual |
| cohere-transcribe-03-2026-Q8_0 | 5 s | 632 | 606 | 0.96 | igual |
| cohere-transcribe-03-2026-Q8_0 | 11 s | 1178 | 1024 | 0.87 | igual |
| cohere-transcribe-03-2026-Q8_0 | 35 s | 4322 | 3518 | 0.81 | igual |
| cohere-transcribe-2.0-BF16 | 5 s | 1130 | 1090 | 0.96 | igual |
| cohere-transcribe-2.0-BF16 | 11 s | 2137 | 1857 | 0.87 | igual |
| cohere-transcribe-2.0-nano-BF16 | 5 s | 395 | 319 | 0.81 | igual |
| cohere-transcribe-2.0-nano-BF16 | 11 s | 740 | 526 | 0.71 | igual |
| cohere-transcribe-2.0-nano-BF16 | 35 s | 2617 | 1884 | 0.72 | igual |
| cohere-transcribe-2.0-nano-F16 | 5 s | 413 | 303 | 0.73 | igual |
| cohere-transcribe-2.0-nano-F16 | 11 s | 754 | 523 | 0.69 | igual |
| cohere-transcribe-2.0-nano-F16 | 35 s | 2625 | 1874 | 0.71 | igual |
| funasr-nano-BF16 | 5 s | 748 | 765 | 1.02 | igual |
| funasr-nano-BF16 | 11 s | 1075 | 1014 | 0.94 | igual |
| funasr-nano-BF16 | 35 s | 4193 | 3991 | 0.95 | igual |
| gigaam-F16 | 5 s | 202 | 178 | 0.88 | igual |
| gigaam-F16 | 11 s | 377 | 327 | 0.87 | igual |
| gigaam-F16 | 35 s | 1241 | 1107 | 0.89 | igual |
| gigaam-v4-e2e-rnnt-Q4_K_M | 5 s | 126 | 131 | 1.04 | igual |
| gigaam-v4-e2e-rnnt-Q4_K_M | 11 s | 211 | 192 | 0.91 | igual |
| gigaam-v4-e2e-rnnt-Q4_K_M | 35 s | 703 | 623 | 0.89 | igual |
| granite-speech-4.1-2b-nar-Q8_0 | 5 s | 881 | 777 | 0.88 | igual |
| granite-speech-4.1-2b-nar-Q8_0 | 11 s | 1608 | 1418 | 0.88 | igual |
| granite-speech-4.1-2b-plus-F16 | 5 s | 3546 | 3460 | 0.98 | igual |
| granite-speech-4.1-2b-plus-F16 | 11 s | 5476 | 5146 | 0.94 | igual |
| granite-speech-4.1-2b-plus-Q8_0 | 5 s | 1579 | 1510 | 0.96 | igual |
| granite-speech-4.1-2b-plus-Q8_0 | 11 s | 2449 | 2327 | 0.95 | igual |
| granite-speech-4.1-2b-Q8_0 | 5 s | 1379 | 1338 | 0.97 | igual |
| granite-speech-4.1-2b-Q8_0 | 11 s | 2311 | 2187 | 0.95 | igual |
| granite-speech-5.0-470m-turboctc-F16 | 5 s | 283 | 283 | 1.00 | igual |
| granite-speech-5.0-470m-turboctc-F16 | 11 s | 530 | 519 | 0.98 | igual |
| granite-speech-5.0-470m-turboctc-F16 | 35 s | 1350 | 1316 | 0.97 | igual |
| lang-id-voxlingua107-ecapa-Q8_0 | 5 s | 52 | 51 | 0.99 | igual |
| lang-id-voxlingua107-ecapa-Q8_0 | 11 s | 130 | 106 | 0.82 | igual salvo la 6.ª cifra |
| lang-id-voxlingua107-ecapa-Q8_0 | 35 s | 389 | 262 | 0.67 | igual |
| medasr-F32 | 5 s | 115 | 93 | 0.81 | igual |
| medasr-F32 | 11 s | 228 | 186 | 0.82 | igual |
| medasr-F32 | 35 s | 713 | 564 | 0.79 | igual |
| moonshine-streaming-tiny-F16 | 5 s | 57 | 49 | 0.86 | igual |
| moonshine-streaming-tiny-F16 | 11 s | 109 | 95 | 0.87 | igual |
| moonshine-streaming-tiny-F16 | 35 s | 771 | 598 | 0.78 | igual |
| moonshine-tiny-F16 | 5 s | 53 | 45 | 0.85 | igual |
| moonshine-tiny-F16 | 11 s | 96 | 79 | 0.82 | igual |
| moonshine-tiny-F16 | 35 s | 502 | 413 | 0.82 | igual |
| MOSS-Transcribe-Diarize-Q8_0 | 5 s | 2838 | 2738 | 0.96 | igual |
| MOSS-Transcribe-Diarize-Q8_0 | 11 s | 3723 | 3701 | 0.99 | igual |
| multitalker-parakeet-streaming-0.6b-v1-F16 | 5 s | 363 | 345 | 0.95 | igual |
| multitalker-parakeet-streaming-0.6b-v1-F16 | 11 s | 637 | 635 | 1.00 | igual |
| multitalker-parakeet-streaming-0.6b-v1-F16 | 35 s | 1952 | 1853 | 0.95 | igual |
| Nemotron-3-Diarization-Q8_0 | 5 s | 62 | 56 | 0.90 | igual |
| Nemotron-3-Diarization-Q8_0 | 11 s | 115 | 118 | 1.03 | igual |
| Nemotron-3-Diarization-Q8_0 | 35 s | 564 | 498 | 0.88 | igual |
| nemotron-speech-streaming-en-0.6b-Q8_0 | 5 s | 236 | 234 | 0.99 | igual |
| nemotron-speech-streaming-en-0.6b-Q8_0 | 11 s | 402 | 399 | 0.99 | igual |
| nemotron-speech-streaming-en-0.6b-Q8_0 | 35 s | 1354 | 1175 | 0.87 | igual |
| odesa-1-mini-F16 | 5 s | 2400 | 2337 | 0.97 | igual |
| odesa-1-mini-F16 | 11 s | 3754 | 3674 | 0.98 | igual |
| omniASR-CTC-300M-v2-F16 | 5 s | 715 | 651 | 0.91 | igual |
| omniASR-CTC-300M-v2-F16 | 11 s | 1514 | 1376 | 0.91 | igual |
| omniASR-CTC-300M-v2-F16 | 35 s | 5614 | 4825 | 0.86 | igual |
| omniASR-LLM-300M-v2-F16 | 5 s | 6117 | 6065 | 0.99 | igual |
| omniASR-LLM-300M-v2-F16 | 11 s | 9830 | 9690 | 0.99 | igual |
| parakeet-tdt_ctc-110m-F16 | 5 s | 83 | 82 | 0.99 | igual |
| parakeet-tdt_ctc-110m-F16 | 11 s | 132 | 132 | 1.00 | igual |
| parakeet-tdt_ctc-110m-F16 | 35 s | 435 | 418 | 0.96 | igual |
| Qwen3-ASR-0.6B-F16 | 5 s | 974 | 967 | 0.99 | igual |
| Qwen3-ASR-0.6B-F16 | 11 s | 1597 | 1619 | 1.01 | igual |
| sava-F32 | 5 s | 90 | 74 | 0.82 | igual |
| sava-F32 | 11 s | 217 | 182 | 0.84 | igual |
| sava-F32 | 35 s | 850 | 739 | 0.87 | igual |
| SenseVoiceSmall-F32 | 5 s | 191 | 168 | 0.88 | igual |
| SenseVoiceSmall-F32 | 11 s | 346 | 293 | 0.85 | igual |
| SenseVoiceSmall-F32 | 35 s | 1106 | 873 | 0.79 | igual |
| silero-vad-v6.2-F32 | 5 s | 2 | 2 | 0.91 | igual |
| silero-vad-v6.2-F32 | 11 s | 6 | 5 | 0.93 | igual |
| silero-vad-v6.2-F32 | 35 s | 15 | 16 | 1.05 | igual |
| smart-turn-v3.2-F16 | 5 s | 28 | 24 | 0.85 | igual |
| smart-turn-v3.2-F16 | 11 s | 27 | 26 | 0.94 | igual |
| smart-turn-v3.2-F16 | 35 s | 27 | 25 | 0.91 | igual |
| sortformer-f16 | 5 s | 102 | 84 | 0.82 | igual |
| sortformer-f16 | 11 s | 187 | 164 | 0.87 | igual |
| sortformer-f16 | 35 s | 1144 | 823 | 0.72 | igual |
| sortformer-q8_0 | 5 s | 101 | 90 | 0.89 | igual |
| sortformer-q8_0 | 11 s | 176 | 155 | 0.88 | igual |
| sortformer-q8_0 | 35 s | 1099 | 788 | 0.72 | igual |
| transcribepsy2-0.6b-F32 | 5 s | 333 | 323 | 0.97 | igual |
| transcribepsy2-0.6b-F32 | 11 s | 614 | 592 | 0.96 | igual |
| transcribepsy2-0.6b-F32 | 35 s | 1816 | 1769 | 0.97 | igual |
| Voxtral-Mini-4B-Realtime-2602-Q4_K_M | 5 s | 5102 | 5114 | 1.00 | igual |
| Voxtral-Mini-4B-Realtime-2602-Q4_K_M | 11 s | 9743 | 9628 | 0.99 | igual |
| voxtral-q4 | 5 s | 5827 | 5902 | 1.01 | igual |
| voxtral-q4 | 11 s | 6767 | 6786 | 1.00 | igual |
| wav2vec2-base-960h-F16 | 5 s | 305 | 283 | 0.93 | igual |
| wav2vec2-base-960h-F16 | 11 s | 679 | 612 | 0.90 | igual |
| wav2vec2-base-960h-F16 | 35 s | 2366 | 2123 | 0.90 | igual |
| wav2vec2-base-960h-F32 | 5 s | 327 | 285 | 0.87 | igual |
| wav2vec2-base-960h-F32 | 11 s | 828 | 645 | 0.78 | igual |
| wav2vec2-base-960h-F32 | 35 s | 2399 | 2094 | 0.87 | igual |
| wav2vec2-large-960h-lv60-self-F16 | 5 s | 713 | 639 | 0.90 | igual |
| wav2vec2-large-960h-lv60-self-F16 | 11 s | 1514 | 1380 | 0.91 | igual |
| wav2vec2-large-960h-lv60-self-F16 | 35 s | 5729 | 4765 | 0.83 | igual |
| whisper-tiny-F16 | 5 s | 182 | 161 | 0.88 | igual |
| whisper-tiny-F16 | 11 s | 197 | 177 | 0.90 | igual |
| whisper-tiny-F16 | 35 s | 585 | 544 | 0.93 | igual |

111 medidas, 0 más de un 5 % más lentas.

## GPU

| Modelo | Audio | Burn | forja | forja/Burn | Texto |
|---|---|---:|---:|---:|---|
| canary-180m-flash-F16 | 5 s | 191 | 183 | 0.96 | igual |
| canary-180m-flash-F16 | 11 s | 278 | 242 | 0.87 | igual |
| canary-180m-flash-F16 | 35 s | 1346 | 1142 | 0.85 | igual |
| canary-1b-v2-Q8_0 | 5 s | 341 | 298 | 0.87 | igual |
| canary-1b-v2-Q8_0 | 11 s | 464 | 400 | 0.86 | igual |
| canary-1b-v2-Q8_0 | 35 s | 1923 | 1589 | 0.83 | igual |
| canary-qwen-2.5b-Q8_0 | 5 s | 7643 | 1019 | 0.13 | igual |
| canary-qwen-2.5b-Q8_0 | 11 s | 8811 | 1451 | 0.16 | igual |
| cohere-transcribe-03-2026-Q8_0 | 5 s | 1596 | 505 | 0.32 | igual |
| cohere-transcribe-03-2026-Q8_0 | 11 s | 2127 | 676 | 0.32 | igual |
| cohere-transcribe-03-2026-Q8_0 | 35 s | 9465 | 2273 | 0.24 | igual |
| cohere-transcribe-2.0-nano-BF16 | 5 s | 232 | 201 | 0.87 | igual |
| cohere-transcribe-2.0-nano-BF16 | 11 s | 357 | 287 | 0.80 | igual |
| cohere-transcribe-2.0-nano-BF16 | 35 s | 1437 | 1174 | 0.82 | igual |
| cohere-transcribe-2.0-nano-F16 | 5 s | 227 | 196 | 0.86 | igual |
| cohere-transcribe-2.0-nano-F16 | 11 s | 353 | 289 | 0.82 | igual |
| cohere-transcribe-2.0-nano-F16 | 35 s | 1446 | 1176 | 0.81 | igual |
| funasr-nano-BF16 | 5 s | 3138 | 689 | 0.22 | igual |
| funasr-nano-BF16 | 11 s | 3915 | 865 | 0.22 | igual |
| gigaam-F16 | 5 s | 85 | 80 | 0.94 | igual |
| gigaam-F16 | 11 s | 122 | 115 | 0.94 | igual |
| gigaam-F16 | 35 s | 418 | 364 | 0.87 | igual |
| gigaam-v4-e2e-rnnt-Q4_K_M | 5 s | 83 | 81 | 0.98 | igual |
| gigaam-v4-e2e-rnnt-Q4_K_M | 11 s | 122 | 115 | 0.94 | igual |
| gigaam-v4-e2e-rnnt-Q4_K_M | 35 s | 415 | 363 | 0.87 | igual |
| granite-speech-4.1-2b-nar-Q8_0 | 5 s | 344 | 666 | 1.94 | **Burn: vacío** |
| granite-speech-4.1-2b-nar-Q8_0 | 11 s | 491 | 950 | 1.93 | **Burn: vacío** |
| granite-speech-4.1-2b-plus-Q8_0 | 5 s | 9397 | 1220 | 0.13 | igual |
| granite-speech-4.1-2b-plus-Q8_0 | 11 s | 12994 | 1781 | 0.14 | igual |
| granite-speech-4.1-2b-Q8_0 | 5 s | 8161 | 1091 | 0.13 | igual |
| granite-speech-4.1-2b-Q8_0 | 11 s | 13483 | 1699 | 0.13 | igual |
| granite-speech-5.0-470m-turboctc-F16 | 5 s | 119 | 109 | 0.92 | igual |
| granite-speech-5.0-470m-turboctc-F16 | 11 s | 181 | 156 | 0.86 | igual |
| granite-speech-5.0-470m-turboctc-F16 | 35 s | 485 | 377 | 0.78 | igual |
| lang-id-voxlingua107-ecapa-Q8_0 | 5 s | 25 | 26 | 1.04 | igual salvo la 6.ª cifra |
| lang-id-voxlingua107-ecapa-Q8_0 | 11 s | 43 | 43 | 1.02 | igual salvo la 6.ª cifra |
| lang-id-voxlingua107-ecapa-Q8_0 | 35 s | 101 | 101 | 1.00 | igual salvo la 6.ª cifra |
| medasr-F32 | 5 s | 76 | 60 | 0.79 | igual |
| medasr-F32 | 11 s | 131 | 87 | 0.66 | igual |
| medasr-F32 | 35 s | 258 | 221 | 0.86 | igual |
| moonshine-streaming-tiny-F16 | 5 s | 215 | 38 | 0.18 | igual |
| moonshine-streaming-tiny-F16 | 11 s | 326 | 71 | 0.22 | igual |
| moonshine-streaming-tiny-F16 | 35 s | 1632 | 522 | 0.32 | igual |
| moonshine-tiny-F16 | 5 s | 49 | 33 | 0.67 | igual |
| moonshine-tiny-F16 | 11 s | 85 | 48 | 0.56 | igual |
| moonshine-tiny-F16 | 35 s | 387 | 320 | 0.83 | igual |
| MOSS-Transcribe-Diarize-Q8_0 | 5 s | 6831 | 1522 | 0.22 | igual |
| MOSS-Transcribe-Diarize-Q8_0 | 11 s | 13558 | 2325 | 0.17 | igual |
| multitalker-parakeet-streaming-0.6b-v1-F16 | 5 s | 188 | 165 | 0.88 | igual |
| multitalker-parakeet-streaming-0.6b-v1-F16 | 11 s | 287 | 224 | 0.78 | igual |
| multitalker-parakeet-streaming-0.6b-v1-F16 | 35 s | 957 | 618 | 0.65 | igual |
| Nemotron-3-Diarization-Q8_0 | 5 s | 47 | 47 | 1.01 | igual |
| Nemotron-3-Diarization-Q8_0 | 11 s | 56 | 56 | 1.00 | igual |
| Nemotron-3-Diarization-Q8_0 | 35 s | 208 | 199 | 0.95 | igual |
| nemotron-speech-streaming-en-0.6b-Q8_0 | 5 s | 184 | 161 | 0.88 | igual |
| nemotron-speech-streaming-en-0.6b-Q8_0 | 11 s | 290 | 217 | 0.75 | igual |
| nemotron-speech-streaming-en-0.6b-Q8_0 | 35 s | 960 | 620 | 0.65 | igual |
| omniASR-CTC-300M-v2-F16 | 5 s | 411 | 249 | 0.61 | igual |
| omniASR-CTC-300M-v2-F16 | 11 s | 911 | 550 | 0.60 | igual |
| omniASR-CTC-300M-v2-F16 | 35 s | 2971 | 2113 | 0.71 | igual |
| parakeet-tdt_ctc-110m-F16 | 5 s | 80 | 74 | 0.93 | igual |
| parakeet-tdt_ctc-110m-F16 | 11 s | 106 | 86 | 0.81 | igual |
| parakeet-tdt_ctc-110m-F16 | 35 s | 326 | 225 | 0.69 | igual |
| Qwen3-ASR-0.6B-F16 | 5 s | 932 | 918 | 0.98 | igual |
| Qwen3-ASR-0.6B-F16 | 11 s | 1479 | 1490 | 1.01 | igual |
| sava-F32 | 5 s | 97 | 89 | 0.92 | igual |
| sava-F32 | 11 s | 251 | 233 | 0.93 | igual |
| sava-F32 | 35 s | 901 | 828 | 0.92 | igual |
| SenseVoiceSmall-F32 | 5 s | 138 | 113 | 0.82 | igual |
| SenseVoiceSmall-F32 | 11 s | 200 | 163 | 0.81 | igual |
| SenseVoiceSmall-F32 | 35 s | 546 | 478 | 0.88 | igual |
| silero-vad-v6.2-F32 | 5 s | 3 | 3 | 0.90 | igual |
| silero-vad-v6.2-F32 | 11 s | 6 | 6 | 0.94 | igual |
| silero-vad-v6.2-F32 | 35 s | 19 | 24 | 1.25 | igual |
| smart-turn-v3.2-F16 | 5 s | 18 | 15 | 0.81 | igual salvo la 6.ª cifra |
| smart-turn-v3.2-F16 | 11 s | 17 | 16 | 0.92 | igual |
| smart-turn-v3.2-F16 | 35 s | 17 | 15 | 0.90 | igual salvo la 6.ª cifra |
| sortformer-f16 | 5 s | 86 | 90 | 1.04 | igual |
| sortformer-f16 | 11 s | 146 | 110 | 0.76 | igual |
| sortformer-f16 | 35 s | 577 | 416 | 0.72 | igual |
| sortformer-q8_0 | 5 s | 86 | 92 | 1.07 | igual |
| sortformer-q8_0 | 11 s | 138 | 108 | 0.78 | igual |
| sortformer-q8_0 | 35 s | 580 | 416 | 0.72 | igual |
| transcribepsy2-0.6b-F32 | 5 s | 238 | 216 | 0.91 | igual |
| transcribepsy2-0.6b-F32 | 11 s | 329 | 286 | 0.87 | igual |
| transcribepsy2-0.6b-F32 | 35 s | 1034 | 684 | 0.66 | igual |
| Voxtral-Mini-4B-Realtime-2602-Q4_K_M | 5 s | 17770 | 15287 | 0.86 | igual |
| Voxtral-Mini-4B-Realtime-2602-Q4_K_M | 11 s | 39582 | 34151 | 0.86 | igual |
| voxtral-q4 | 5 s | 4280 | 4228 | 0.99 | igual |
| voxtral-q4 | 11 s | 4840 | 4802 | 0.99 | igual |
| wav2vec2-base-960h-F16 | 5 s | 207 | 154 | 0.74 | igual |
| wav2vec2-base-960h-F16 | 11 s | 510 | 356 | 0.70 | igual |
| wav2vec2-base-960h-F16 | 35 s | 1548 | 1277 | 0.82 | igual |
| wav2vec2-base-960h-F32 | 5 s | 213 | 160 | 0.75 | igual |
| wav2vec2-base-960h-F32 | 11 s | 588 | 366 | 0.62 | igual |
| wav2vec2-base-960h-F32 | 35 s | 1563 | 1280 | 0.82 | igual |
| wav2vec2-large-960h-lv60-self-F16 | 5 s | 405 | 236 | 0.58 | igual |
| wav2vec2-large-960h-lv60-self-F16 | 11 s | 955 | 531 | 0.56 | igual |
| wav2vec2-large-960h-lv60-self-F16 | 35 s | 2959 | 2003 | 0.68 | igual |
| whisper-tiny-F16 | 5 s | 109 | 107 | 0.98 | igual |
| whisper-tiny-F16 | 11 s | 126 | 118 | 0.94 | igual |
| whisper-tiny-F16 | 35 s | 426 | 410 | 0.96 | igual |

102 medidas, 2 más de un 5 % más lentas.

