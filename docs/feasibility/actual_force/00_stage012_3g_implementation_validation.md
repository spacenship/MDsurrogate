# Actual-force feasibility: Stage 0–2 및 Stage 3G 구현·검증 요약

## 목적과 범위

이 문서는 HeavyFlow actual-current-force feasibility의 현재 완료 범위를
정리한다.

```text
raw mdCATH trajectory / direct current force
    -> Stage 0: ActualForceBatch + normalizer + identity contract
    -> Stage 1–2: frozen geometry/context backbone
    -> Stage 3G: geometry-derived atom/pair latent
    -> (향후) Stage 3F / Stage 4 flow decoder
```

완료 범위는 Stage 0–2 및 Stage 3G의 계약, 기존 HeavyFlow 모듈 재사용,
checkpoint 호환, 단위/연결 검증까지다. Stage 3F 학습, flow decoder 변경,
장시간 corpus 학습, 신규 자동 다운로드는 이 구현 범위에 포함하지 않는다.

## 구현 내용

### Stage 0 — actual current-force 데이터 계약

`feasibility/actual_force/contracts.py`의 `ActualForceBatch`가 기존
`HeavyFlowSample`을 감싼다.

| 항목 | 계약 |
| --- | --- |
| 좌표 history | `x_history [B,H,N,3]`, 기존 HeavyFlow condition 사용 |
| 현재 실제 힘 | `force_current_raw [B,N,3]`, 직접 heavy-atom target |
| 정규화 힘 | `force_current = force_current_raw / scalar_RMS` |
| 미래 좌표 | `x_future [B,N,3]`, target 전용; Stage 1–3G 입력 불가 |
| identity | `(chain, resid, insertion code, residue name, atom name, topology index)`가 좌표와 force에 동일 순서로 존재 |
| history | early frame 반복 여부를 `history_mask [B,H]`로 명시 |
| 변환 | Å 좌표, `kcal/mol/Å` force, centered gauge 및 rigid rotation metadata 기록 |

force/coordinate atom identity가 다르거나 force가 원본 current target과 다르면
경계에서 즉시 실패한다. 회전 augmentation은 좌표와 force 벡터에 같은 rotation을
적용하고 translation은 좌표에만 적용한다.

### Stage 0 normalizer 및 데이터 연결

- `dataset.py`의 `ActualForceTemporalDataset`는 기존
  `HeavyFlowTemporalPairDataset` 및 mdCATH topology 검증을 재사용한다.
- 허용 lag는 `1, 2, 4, 8 ns`이고 default는 `1 ns`다.
- `normalizer.py`는 선언된 train split의 유효 heavy-atom force component만
  streaming scalar RMS로 계산한다. validation/test force는 fit에 들어가지 않는다.
- normalizer artifact에는 split/calibration manifest hash를 저장하며 다른
  provenance로 재사용하려 하면 거부한다.
- `rotation.py`는 새 chunk 구현이 아니라 기존 500-domain chunk rotation plan을
  호출한다. remainder domain도 정확히 한 번 보존한다.

## 후속 재검증·수정 (packing, leakage, normalizer, control, readiness)

### 하나의 padded→packed atom map

`AtomPacking`은 `atom_mask [B,N]`에서 canonical `index [B,N]` (`padding=-1`),
`batch [M]`, `local_atom [M]`을 만든다. 순서는 batch 우선, 각 batch 내 padded
local atom index 오름차순이다. `ActualForceBatch.packed_force_current()`와
`GeometryPhysicsTrunk`가 모두 이 map을 사용한다. Stage 1 adapter는 existing
current graph의 `packed_index/batch/local_atom`이 이 map과 bytewise 동일하지
않으면 즉시 실패한다. 따라서 `force_current [B,N,3]`, `Z_geo_atom [M,100]`,
pair endpoint `(batch, src_local, dst_local)`가 동일 atom identity를 가리킨다.

mixed 6-atom/4-atom batch를 existing `collate_heavy_flow`으로 padding한 regression은
map `[[0..5], [6..9,-1,-1]]`, packed raw force, atom latent mapping, 모든 pair
endpoint의 active-atom membership을 함께 확인한다.

### Future target preprocessing isolation

temporal dataset는 current example/history/현재 graph을 먼저 만들고 target frame은
`x_future`에만 넣는다. 새 regression은 future frame의 raw coordinate를 123 Å
변경한 reader로 dataset 전처리를 처음부터 재실행한다. `x_history`, raw/normalized
force, masks, Stage 1 atom state/current graph, Stage 3G atom/pair latents가 모두
bitwise 동일하고 `x_future`만 달라야 한다. 이 경로에는 future target에서 current
centering, alignment 또는 rotation을 결정하는 단계가 없다.

### Normalizer 및 rotation reuse

normalizer artifact는 split/calibration hash 외에 calibration scope (`all_train`
또는 immutable `fixed_train_calibration_subset`), scope hash, unit, heavy-atom
selection, algorithm version, all-zero policy를 저장·대조한다. valid heavy atom이
하나도 없으면 명시적으로 실패한다. 모든 유효 force가 0이면 hidden epsilon division
대신 `scale=1`과 정책을 저장한다.

rotation plan은 이미 fit된 artifact의 resolved path와 content SHA-256를 bind한다.
각 chunk는 `normalizer_for_chunk()`에서 정확히 그 reference를 받으며 chunk별 refit
API는 없다. calibration CLI도 scope에 따라 전체 train 또는 사전 선언된 train subset
만 dataset에 전달한다.

### Source force와 control force 분리

`force_current_raw`는 언제나 `sample.targets.force_current`와 exact equality를
검사한다. control은 검증 뒤 `force_input` overlay로만 `actual`, `zero`, `shuffled`
중 선택된다. shuffle은 각 sample의 active atoms 내부 permutation을 명시적으로
보관하며, padding을 source로 쓰지 못한다. magnitude 같은 파생 feature는
`force_input_tensor`에서 계산한다. raw source/무결성 검사는 control 때문에
덮어쓰거나 비활성화할 수 없다.

### Contract-ready와 training-ready

`readiness.py`의 기본 상태는 `contract-ready`다. `training-ready`가 되려면 caller가
임의 선택 없이 concrete Stage-3 checkpoint, split manifest, clear
`test_exposed=false` audit, normalizer artifact를 제공해야 하며 각각의 hash가
`FeasibilityArtifacts`에 기록된다. 이 gate 전에는 실제 training 시작을 허용하지
않는다.

### Stage 1–2 — frozen geometry/context adapter

`upstream.py`의 `FrozenGeometryAdapter`는 `ActualForceBatch.geometry_input()`이
반환하는 target-free `HeavyFlowCondition`만 backbone에 전달한다. 출력
`GeometryCondition`에는 다음만 남긴다.

- padded atom state와 actual e3nn irreps;
- residue context, local atom features, masks, atom-to-residue mapping;
- current `X_t` graph, temperature, lag;
- Stage 0 atom/sample IDs, coordinate-gauge metadata; 및
- target-free source condition.

`force_current`, `x_future`, `mu_pred`, `logvar_pred`는 이 main condition bundle에
없다. Adapter는 기본적으로 backbone 전체를 `requires_grad=False`/`eval()`로
고정하며, 상위 모듈의 `.train()` 호출 뒤에도 frozen mode를 유지한다.

기본 feasibility shape contract는 다음과 같다.

| 구성요소 | 요구 값 |
| --- | --- |
| ESM-C projection | 64 |
| geometry atom irreps | `96x0e + 24x1o + 8x1e + 8x2e` |
| graph | current frame, 6 Å cutoff, 최대 spatial neighbor 32 |
| residue context | 384 |

### Stage 3G — GeometryPhysicsTrunk

`stage3g.py`의 `GeometryPhysicsTrunk`는 기존
`force_md.heavy_flow.PhysicsPredictor`를 재작성하지 않고 감싼다. baseline 표기는
**HF-Geo: geometry-input, common pretrained backbone**이다. 기존 source checkpoint가
force supervision으로 학습됐을 수 있으므로 force-supervision-free라고 부르지
않는다.

실행 순서는 아래처럼 기존 Stage 3과 동일하게 유지된다.

```text
GeometryCondition
  -> C_atom + current X_t graph
  -> existing PhysicsPredictor._pair_latent = Z_geo_pair
  -> same pair tensor used by all existing equivariant message blocks
  -> scalar / polar-vector / axial-vector projections = Z_geo_atom
  -> GeometryLatents

GeometryLatents -> LegacyForceReadout  # explicit diagnostic opt-in only
```

따라서 pair-conditioned message를 block 앞뒤로 옮기지 않았고, 새로운 arbitrary
projection도 만들지 않았다.

| 출력 | 실제 irreps 및 layout | 의미 |
| --- | --- | --- |
| `Z_geo_atom` | `64x0e + 8x1o + 4x1e`, packed `[M,100]` | message block 뒤 기존 projections의 결합 |
| `Z_geo_pair` | `32x0e`, `[E,32]` | current graph edge의 invariant interaction latent |
| legacy diagnostic | `mu [B,N,3]`, `logvar [B,N,1]` | 기존 `ForceHead` 결과; main latent 출력에는 포함되지 않음 |

`Z_geo_pair`는 actual pair force 분해가 아니며, `Z_geo_atom`도 force target 또는
force prediction이 아니다. Stage 3G는 actual force, future target, future geometry로
생성한 neighbor list를 입력으로 받지 않는다.

### Stage 4 연결을 위한 pair-edge 계약

`GeometryLatents`는 pair row마다 `(batch, src_local, dst_local)` endpoint ID,
edge kind, bond type, directed mask 및 source graph/gauge provenance를 보관한다.
기존 graph에는 동일 endpoint에 covalent/spatial edge가 공존할 수 있으므로 sparse
lookup의 실제 unique key는 다음과 같다.

```text
(batch, src_local, dst_local, edge_kind, bond_type)
```

`PairLatentLookup`의 규약은 다음과 같다.

- row 순서가 바뀌어도 stable key로 같은 latent를 찾는다.
- 새 nonbonded `X_s` edge는 zero `[32]`와 `available=False`를 받는다.
- directed edge이므로 reverse edge는 별도 key다.
- 현재 graph에 없는 covalent/bond edge query는 오류로 처리한다.
- batch ID가 key에 포함되므로 cross-protein lookup이 발생하지 않는다.
- dense `N²` pair latent는 만들지 않는다.

### checkpoint·freeze 정책

`load_trained_stage3_model()`은 real `stage3_atom_physics` checkpoint만 strict하게
로드한다. 필요한 조건은 `force_optimized` provenance 및 optimizer step 1 이상이다.

- 공개된 `STAGE3_CHECKPOINT_KEY_MIGRATIONS` map(현재 `{}`)만 적용한다.
- missing/unexpected key는 거부하며 `strict=False`를 사용하지 않는다.
- 같은 checkpoint에서 Stage 1/2 adapter, Stage 3G predictor, legacy force readout를
  함께 추출한다.
- loaded state hash, resolved path, provenance, key 결과, parameter count를 metadata로
  남긴다.
- 모든 추출 모듈은 기본 frozen/eval이고 optimizer에 넣으면 안 된다.

선택·감사된 production checkpoint가 없으면 contract dry run까지만 가능하며
`training_ready: false`다. checkpoint split provenance가 없거나 test-domain이
사전 노출됐다면 formal held-out 결과의 blocker로 기록해야 한다.

## 파일 목록

| 파일 | 책임 |
| --- | --- |
| `feasibility/actual_force/contracts.py` | Stage 0 force/identity/transform 계약 |
| `feasibility/actual_force/dataset.py` | existing temporal dataset adapter |
| `feasibility/actual_force/normalizer.py` | train-only scalar RMS 및 provenance |
| `feasibility/actual_force/rotation.py` | existing 500-domain rotation plan 연결 |
| `feasibility/actual_force/upstream.py` | frozen Stage 1–2 및 strict shared checkpoint loader |
| `feasibility/actual_force/stage3g.py` | typed Stage 3G trunk, legacy diagnostic, sparse pair lookup |
| `configs/feasibility/actual_force_stage012.yaml` | Stage 0–2 feasibility 설정 |
| `configs/feasibility/actual_force_stage3g.yaml` | Stage 3G contract/freeze/lookup 설정 |
| `tests/feasibility/test_actual_force_stage012.py` | Stage 0–2 계약 테스트 |
| `tests/feasibility/test_actual_force_stage3g.py` | Stage 3G 계약 및 regression 테스트 |

## 검증 내용 및 결과

다음 명령으로 검증했다.

```bash
/home/ubuntu/miniforge3/envs/md/bin/python -m pytest -q \
  tests/feasibility/test_actual_force_stage012.py \
  tests/feasibility/test_actual_force_stage3g.py \
  tests/heavy_flow/test_stage3_physics.py
```

기존 기준 결과는 **28 passed**였다. 이번 후속 회귀 테스트를 포함해 아래 명령을
2026-09-18에 재실행한 결과는 **34 passed**다.

검증 범위는 다음과 같다.

| 구분 | 검증 결과 |
| --- | --- |
| Stage 0 shapes/masks/IDs | direct force, history mask, atom identity 정렬 확인 |
| temporal/data guards | allowed lag, same trajectory future, early-frame repeat policy 확인 |
| normalizer | train-only fit, artifact round-trip, scope/unit/atom/version provenance mismatch 거부, all-zero/empty guard 확인 |
| rotation | coordinate/force joint rotation 및 translation 처리 확인 |
| target isolation | Stage 1–2와 Stage 3G에서 current force/future 변경 후 geometry latent 불변 확인 |
| frozen upstream | parameter `requires_grad=False`, value 불변, outer `.train()` 후 eval 유지 확인 |
| Stage 3G refactor | 기존 predictor/head path와 `Z_geo_*`, legacy `mu/logvar` 일치 (`float32`, `atol=rtol=1e-6`) |
| equivariance | scalar/pair invariant, polar/axial vector rotation equivariant 확인 |
| pair lookup | reorder, new edge, reverse direction, cross-batch, missing bond 동작 확인 |
| degenerate layout | empty edge, padding에서 finite output 및 safe backward 확인 |
| chunk harness | 기존 500-domain rotation plan에 대한 one-forward smoke 확인 |
| new isolation/mapping | mixed padding common packing, future-mutation preprocessing isolation, source/control separation, artifact readiness gate 회귀 추가 |
| existing Stage 3 regression | 기존 `tests/heavy_flow/test_stage3_physics.py` 통과 |

## 현재 readiness 및 다음 단계

Stage 3F는 이제 `GeometryCondition`과 `GeometryLatents`를 입력으로 연결할 수
있다. 다만 실제 feasibility training 또는 held-out 수치 보고 전에는 아래 외부
artifact를 고정·검증해야 한다.

1. immutable production split manifest 및 test-domain exposure audit;
2. force/coordinate quarantine audit;
3. 전체 train 또는 사전에 고정한 train calibration subset normalizer artifact와 calibration provenance;
4. compatible trained Stage-3 checkpoint, strict load 결과 및 weight hash.

이 조건이 충족되기 전에는 Stage 0–2/3G 구현은 contract-ready 상태이지만 formal
held-out experiment 또는 downstream training-ready 상태라고 보고하지 않는다.
