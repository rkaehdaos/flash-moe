# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 프로젝트 개요

Apple Silicon 단일 머신(48GB 통합 메모리 권장)에서 **Qwen3.5-397B-A17B MoE 모델**을 SSD 스트리밍으로 추론하는 순수 C/Objective‑C/Metal 엔진. 토큰마다 약 240개 expert(4 expert × 60 레이어)를 SSD에서 pread로 끌어와 Metal로 디퀀트 matvec을 돌린다. llama.cpp / MLX / PyTorch 의존성 없음(추론 시점). 4‑bit에서 ~3.3–4.4 tok/s, 2‑bit에서 ~5.7 tok/s.

`README.md`는 이 파일에 대한 심볼릭 링크다 — 새로 만들지 말고 이 파일을 수정할 것.

## 자주 쓰는 명령

빌드/벤치마크/실행은 모두 `metal_infer/` 안에서:

```bash
cd metal_infer
make              # infer + metal_infer 빌드 (기본 타깃)
make chat         # 인터랙티브 chat TUI 빌드
make clean        # 산출물 제거
```

Metal 셰이더는 `MTLDevice newLibraryWithSource:`로 런타임 컴파일된다. `make metallib`(오프라인 컴파일)는 선택사항.

추론:
```bash
./infer --prompt "Explain quantum computing" --tokens 100   # 기본 K=4
./infer --prompt "Hello" --tokens 20 --timing               # 레이어별 타이밍 표
./infer --prompt "..." --tokens 100 --2bit                  # 2-bit (JSON/도구 호출 깨짐 주의)
./infer --serve 8000                                        # OpenAI 호환 HTTP/SSE 서버
./chat --port 8000 --show-think                             # chat 클라이언트 (별도 프로세스)
./chat --resume <session_id>                                # 이전 세션 이어가기
```

검증/벤치마크 (단일 expert부터 60-layer 전체까지):
```bash
make verify       # 단일 expert: Metal vs CPU 참조 일치 검증
make bench        # 단일 expert 10회 (--fast --benchmark)
make moe          # 한 레이어 K experts MoE forward
make moebench     # 한 레이어 MoE 10회
make full         # 60-layer 전체 forward (K=4)
make fullbench    # 60-layer 전체 3회
```

`results.tsv`에 실험 결과를 한 줄씩 추가한다. 컬럼: `commit\tmodel\tparams_B\tactive_B\ttok_sec\tttft_ms\tmem_gb\tstatus\tdescription`. `status`는 `keep` 또는 `discard`. `python progress.py`로 `progress.png` 시각화.

## 1회성 모델 데이터 셋업

전체 절차는 `ONBOARDING.md` 참조. Python은 `mise.toml`로 3.13.13 고정. 가상 환경에서 `numpy safetensors torch` 설치 후 `metal_infer/`에서:

```bash
python extract_weights.py        # → metal_infer/model_weights.bin (~5.5GB) + .json
python generate_expert_index.py  # → metal_infer/expert_index.json (~100KB)
python ../repack_experts.py      # → ./packed_experts/layer_XX.bin × 60 (~209GB), 기본은 cwd
python export_vocab.py           # → metal_infer/vocab.bin (~2.2MB)
python export_tokenizer.py       # → metal_infer/tokenizer.bin (~7.8MB)
```

2-bit 사용 시 `repack_experts_2bit.py --input-dir ./packed_experts --output-dir ./packed_experts_2bit`로 별도 변환.

### 모델 경로 / 스냅샷 해시 / experts_dir 해소

**Python 스크립트 (1회성)**: hf cache의 safetensors를 읽는다. 기본 경로는 `~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-397B-A17B-4bit/snapshots/<hash>`. 새 스냅샷을 받으면 각 스크립트의 `--model` 기본값을 갱신하거나 명령줄에서 `--model <PATH>`로 지정.

**런타임 (`infer`/`metal_infer`)**: packed_experts의 부모 디렉토리(`experts_dir`)를 다음 우선순위로 결정:
1. `--experts-dir <PATH>` CLI 플래그
2. `FLASH_MOE_EXPERTS_DIR` 환경변수
3. cwd에 `./packed_experts/layer_00.bin`이 있으면 `.`
4. `<MODEL_PATH_SUFFIX>` 레거시 폴백

따라서 `MODEL_PATH_SUFFIX`(infer.m line 127, main.m line 81)는 더 이상 필수가 아니다. ONBOARDING 단계 12 완료 후엔 hf cache 디렉토리 자체를 지워도 추론이 동작한다.

## 아키텍처 메모

### 세 개의 바이너리

- **`main.m` → `metal_infer`** (~1850줄): 단일 expert, 단일 레이어, 60-layer 벤치마크용. 셰이더 검증/실험 하네스. `--full --k 4` 모드에서 더블 버퍼링 I/O 시연.
- **`infer.m` → `infer`** (~7150줄, 가장 큰 파일): 임베딩 → 60 트랜스포머 레이어 → final norm → lm_head → 샘플링까지의 완전한 토큰 생성. `--serve PORT`로 OpenAI 호환 HTTP/SSE 서버 모드 내장.
- **`chat.m` → `chat`** (~760줄): 얇은 HTTP/SSE 클라이언트 + linenoise 라인 에디터. 추론 안 함. 대화는 `~/.flash-moe/sessions/<id>.jsonl`에 저장.

### 모델 모양 (Qwen3.5-397B-A17B)

- 60 레이어 = **45 linear-attention (GatedDeltaNet) + 15 full-attention** (4 레이어마다 한 번 = `FULL_ATTN_INTERVAL`)
- `hidden=4096`, `head_dim=256`, `attn_heads=32`, `kv_heads=2`
- 512 experts/레이어, native top-K=10 (실용적으로 K=4가 기본)
- 레이어마다 항상 활성인 **shared expert**
- 4-bit / 2-bit 모두 affine 양자화, `group_size=64`, scale/bias는 bfloat16

### 가중치 스토리지 분리

- **비전문가 가중치 (~5.5GB)**: 시작 시 `model_weights.bin`을 mmap. 토큰마다 한 번만 메모리 접근.
- **전문가 가중치 (~209GB 4-bit / ~120GB 2-bit)**: 토큰마다 4 expert × 60 레이어 = **240 pread**. 사용자 영역 캐시 없음 — OS 페이지 캐시에 전적으로 의존.

전문가 파일 레이아웃: `<experts_dir>/packed_experts/layer_XX.bin` 한 파일에 512 expert가 연속 배치 (`experts_dir` 해소 규칙은 위의 "모델 경로 / experts_dir 해소" 참고). expert E의 시작 = `E × EXPERT_SIZE` (4-bit: 7077888 / 2-bit: 3932160 바이트). 한 expert 안의 9 컴포넌트(gate/up/down × weight/scales/biases) 오프셋은 `infer.m`/`main.m` 상단의 컴파일 타임 상수.

### 레이어당 파이프라인 (`infer.m: fused_layer_forward`, ~4900–5230)

세 개의 Metal 커맨드 버퍼로 분할되어 GPU/CPU/SSD가 겹쳐 돈다:

- **CMD1** — 어텐션 입력 프로젝션 (3–4 dispatch). 끝나길 기다린 뒤 CPU가 RoPE/softmax/delta-net 어텐션 계산.
- **CMD2** — o_proj + residual_add + post-attention RMS norm + 라우팅 gate_proj + shared expert gate/up. 끝나면 CPU가 softmax + top-K + **4-thread 병렬 pread**로 K개 expert를 Metal shared 버퍼에 적재.
- **CMD3 (deferred commit)** — K expert forward (gate+up 합성, SwiGLU+down 합성) + shared SwiGLU/down + GPU-side weighted combine + residual + 다음 레이어 input_norm. wait는 다음 레이어 CMD1 직전까지 미룬다.

`MAX_K=8` 멀티 expert 버퍼와 두 세트의 expert data 버퍼(`buf_multi_expert_data` / `_B`)는 cross-layer pread 오버랩을 위한 인프라(`docs/plan-async-pread-pipeline.md`).

### Metal 커널들 (`shaders.metal`, ~1300줄)

기본 4-bit 커널은 **`dequant_matvec_4bit_v3`**: 8 row/threadgroup, threadgroup 공유 입력 캐시, FMA 형태로 재배치(`fma(nibble, scale*x, bias*x)`). 그 외 `dequant_matvec_2bit`, `swiglu_fused[/_vec4]`, `weighted_sum`, `rms_norm_*`. 비교용으로 `_naive` / `_fast` / `_v4` / `_batched` 변형이 남아 있음 — 새 커널 실험할 때 참고.

## 수정 전 반드시 알아야 할 결정들

`docs/` 의 메모는 **어떤 길이 막혔는지** 기록이다. 같은 함정에 다시 빠지지 않도록 변경 전에 훑을 것:

- **OS 페이지 캐시를 신뢰한다.** Metal LRU 캐시(500–3000), malloc 제로카피 캐시(2581/18GB), mmap+memcpy 모두 시도했고 모두 캐시가 없는 쪽보다 느렸다. wired memory 압박이 OS 컴프레서 thrashing(60k–130k decompress/s)을 유발해 시스템 전체를 끌어내린다. 38% 속도 향상의 원천은 캐시 코드를 *삭제*한 것이었다. (`docs/io-and-gpu-exploration.md`)
- **통합 메모리에서 SSD DMA와 GPU 컴퓨트는 겹쳐 못 돌린다.** F_RDADVISE 프리페치는 expert_io를 −31% 줄였지만 cmd2_wait를 +73% 늘렸다. SSD DMA와 GPU dequant 매트벡이 같은 메모리 컨트롤러를 두고 경합한다. 직렬 GPU→SSD→GPU 파이프라인이 하드웨어상 최적이다. (`docs/optimization-experiments-q4.md`)
- **2-bit는 JSON/도구 호출을 깨뜨린다** — 인용 부호가 백슬래시로 손상. 도구 호출 워크로드는 4-bit 유지. 단순 텍스트 생성에서는 2-bit가 5.7 tok/s로 더 빠름.
- **현재 4-bit 베이스라인**: M3 Max 48GB에서 지속 ~4.4 tok/s. 분할은 56% expert I/O / 41% GPU dequant matvec / 3% CPU.
- **kernel I/O 힌트는 모두 효과 없거나 마이너스**: `F_NOCACHE` `F_RDAHEAD` `F_RDADVISE` `MADV_*` 전부 시도. 기본 동작이 이미 최적.
- **버퍼 2MB 정렬은 페이지 캐시 hit에서 3.6× 더 빠름** (cold SSD에서는 NAND 레이턴시가 지배해 무관). `posix_memalign` + `newBufferWithBytesNoCopy` 조합으로 구현됨.
- **temporal/MLP expert 예측 모두 실패**: 25% 시간적 hit rate가 K=4 병렬 read에서 P(all 4 hit)=0.4%로 이어진다. predictor 인프라(`g_pred_enabled`, `g_prefetch_experts`)는 코드에 남아 있지만 기본 비활성.
- **LZ4 expert 압축은 −13%**: M3 Max SSD가 너무 빨라서 CPU 압축 해제(41 GB/s)가 warm cache 읽기를 따라가지 못함.

## 도움이 될 만한 실험 흔적

- `results.tsv` (루트 + `metal_infer/`): 모든 실험의 tok/s + keep/discard 판정.
- `docs/io-and-gpu-exploration.md`: I/O 및 GPU 프로파일링 결론.
- `docs/optimization-experiments-q4.md`: 4-bit 트랙에서 시도한 최적화들의 결과표.
- `docs/plan-async-pread-pipeline.md`, `docs/plan-io-experiments.md`: 다음 시도 후보 (구현 안 됨).
- `paper/flash_moe.tex`/`pdf`: 시스템 전체 설명 글.
