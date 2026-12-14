# Prompt 2 — HeavyFlow actual-force feasibility: Stage 3G 분리

당신은 현재 HeavyFlow 저장소의 actual-force feasibility를 구현하는 coding agent다. Stage 0·1·2와 기존 500-domain chunk rotation 연결은 앞선 단계에서 완료했다. 이번에는 기존 Stage 3을 geometry-derived latent 경로와 force prediction head로 분리한다.

## 1. 목표 및 범위

이번 모듈의 논리적 이름은 `GeometryPhysicsTrunk`, 단계명은 **Stage 3G**다.

`Stage 1/2 → G_t → Stage 3G → Z_geo_atom, Z_geo_pair`

- G는 입력이 geometry-derived feature라는 뜻이다. 기존 force supervision으로 학습된 가중치를 재사용할 수 있으므로 force 학습 이력이 없다는 뜻은 아니다.
- Stage 3G는 actual force를 입력받지 않는다.
- 기존 HeavyFlow의 3-block equivariant physics network 및 latent readout을 재사용한다. predicted atom-force mean/log-variance head는 diagnostic/legacy 경로로 분리한다.
- 이번에는 Stage 3F나 flow decoder 학습을 구현하지 않는다. 구조 분리·checkpoint 호환·condition 계약을 완료한다.
- 사용자 변경, 기존 모델 동작, 원본 checkpoint를 보존한다. 전체 학습과 자동 다운로드는 하지 않는다.

## 2. 시작 점검

1. `AGENTS.md`, git status, `docs/feasibility/actual_force/01_stage012_handoff.md`와 실제 코드·테스트를 읽는다.
2. Stage 3의 forward, atom/pair latent 생성 시점, pair-conditioned messages, force head, checkpoint state_dict key를 추적한다.
3. 기존 그림 기준 latent는 atom `64x0e+8x1o+4x1e`(총 100D), pair 32D다. 실제 checkpoint/config로 검증하고 표로 남긴다. 그림과 다르면 arbitrary projection으로 숨기지 않는다.
4. pair latent가 invariant scalar인지 equivariant인지 확인하고 parity/edge 방향 규약을 명시한다.
5. Stage 1/2 checkpoint의 학습 split과 weight hash를 확인한다. test-domain 사전 노출이 있거나 provenance가 없으면 formal held-out 결과의 blocker로 기록한다.

## 3. 기존 Stage 3 분리 방법

원래 계산:

`G_t → equivariant blocks → atom/pair latent → force-message/readout → μ_pred, logvar_pred`

이를 다음 API로 분리하되 실제 코드 스타일을 따른다.

```text
geometry_latents = geometry_physics_trunk(geometry_condition)
diagnostics = legacy_force_readout(geometry_latents, ...)  # 별도 opt-in
```

- `Z_geo_atom`, `Z_geo_pair`가 기존 forward 어느 시점의 tensor인지 정확히 정의한다.
- force head 전용 연산과 latent 생성에 필요한 연산을 구분한다. 기존 pair-conditioned message를 임의로 앞/뒤로 이동하지 않는다.
- 가능한 경우 기존 submodule을 그대로 감싸고 weight를 재사용한다. legacy full forward는 같은 μ/logvar를 반환해야 한다.
- `Z_geo_*`는 힘 그 자체가 아니며 pair latent도 실제 pair force 분해라고 부르지 않는다.
- future target, actual force, future geometry로 만든 neighbor list는 이 경로에 들어오면 안 된다.

## 4. 명시적 출력 계약

`GeometryLatents`에는 다음을 포함한다.

| 필드 | 내용 |
|---|---|
| `atom_latent` | 원자별 Z_geo, `[B,N,D_Z]` 또는 packed |
| `atom_irreps` | 실제 irreps와 tensor layout |
| `pair_latent` | current graph edge별 `[E,D_pair]` |
| `pair_edge_index` | `(batch/protein, src_atom, dst_atom)`에 대한 명확한 대응 |
| `pair_irreps`, `pair_mask` | pair 타입, 마스크, directed edge 규약 |
| `atom_ids`, `sample_ids` | Stage 0과 동일한 identity |
| `source_graph/gauge` | current X_t 기준 edge 및 좌표계 provenance |

기존 G_t, residue_context, masks는 GeometryCondition에서 유지한다. main condition bundle에는 `mu_pred`, `logvar_pred`를 넣지 않는다. backward compatibility가 필요하면 명시적인 legacy 모드에서만 반환한다.

force 통계를 사용한 normalizer가 존재해도 actual force tensor를 읽는 것은 별개다. no-force 경로의 데이터 접근을 테스트로 검증한다.

## 5. 체크포인트 및 freeze

- 사전학습된 projection + Stage 1/2 + Stage 3G를 같은 checkpoint에서 로드하고 주 feasibility의 기본값으로 모두 freeze/eval한다.
- key 변경은 명시적 migration map으로 처리한다. 필요한 weight가 빠진 것을 `strict=False`로 무시하지 않는다. 의도적으로 제외한 force-head key만 allowlist에 넣는다.
- missing/unexpected keys, frozen/trainable counts, parameter hash, provenance를 저장한다.
- optimizer에는 frozen trunk가 들어가지 않아야 하며 outer `.train()` 호출 후에도 frozen dropout/normalization 모드가 유지되어야 한다.
- 기존 checkpoint가 없거나 핵심 latent weight가 불일치하면 dry run까지만 하고 학습-ready로 보고하지 않는다.
- 신규 upstream 학습/Stage 3G unfreeze는 이번 기본 실험에 포함하지 않는다.

## 6. 후속 Stage 4와의 edge 계약

Stage 3G pair latent는 **X_t graph의 edge**에 붙는다. 후속 Stage 4는 noisy X_s에서 graph를 다시 만들므로 edge row 번호를 그대로 공유할 수 없다.

- current pair latent를 안정적인 directed atom-pair ID와 함께 저장한다.
- graph 순서가 바뀌어도 `(sample, src, dst)`로 lookup할 수 있어야 한다.
- Stage 4의 새 edge에 current pair latent가 없으면 zero + available mask를 주는 계약을 정의한다. bond edge는 항상 올바르게 매칭되어야 한다.
- 이번에는 lookup helper/테스트까지만 만들 수 있다. decoder graph 정책을 바꾸거나 dense N² latent를 만들지 않는다.

## 7. 테스트

1. 동일 checkpoint·입력·eval 조건에서 refactor 이전/이후 latent 및 legacy μ/logvar 출력 일치. dtype별 tolerance를 명시한다.
2. force_current를 바꾸거나 제거해도 G_t, residue_context, Z_geo_*가 동일.
3. x_future 변경에 대한 invariance.
4. rotation equivariance, pair scalar invariance, atom permutation 및 edge row permutation 대응.
5. graph 재정렬/new edge/reversed directed edge/cross-batch pair lookup 테스트.
6. zero feature, empty edge, padding, mixed sequence length에서 finite output 및 안전한 backward.
7. frozen 파라미터의 grad와 값 변화가 없음, train/eval 반복 후에도 일치.
8. 기존 500-domain chunk harness에 연결한 작은 smoke. 새 chunk implementation을 만들지 않는다.

## 8. 산출물

- GeometryPhysicsTrunk adapter/refactor, typed output, 명시적 checkpoint loader, 위 테스트.
- `docs/feasibility/actual_force/02_stage3g_handoff.md`: 실제 모듈과 key 매핑, dims/irreps, pair-edge lookup 규약, freeze 상태, provenance, 테스트 및 blocker.
- baseline 명칭을 `HF-Geo: geometry-input, common pretrained backbone`으로 명시한다. force-supervision-free baseline이라고 쓰지 않는다.
- Stage 3F가 GeometryCondition + GeometryLatents를 받아 연결할 수 있으면 이 단계는 완료다. 장시간 학습은 실행하지 않는다.

참고: [e3nn 공식 문서](https://docs.e3nn.org/en/stable/api/o3/o3_irreps.html)
