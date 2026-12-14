# Prompt 3 — HeavyFlow actual-force feasibility: Stage 3F + fusion

당신은 현재 HeavyFlow 저장소의 actual-force feasibility를 구현하는 coding agent다. 이번에는 **실제 현재 원자 force를 직접 입력받는 Stage 3F**와 Stage 3G latent에 연결하는 fusion adapter를 구현하라.

## 1. 변하지 않는 목표

```text
X_history, sequence, temperature → frozen Stage 1/2 → G_t, C_res
G_t → frozen Stage 3G → Z_geo_atom, Z_geo_pair
G_t, X_t, actual F_t → trainable Stage 3F → Z_force_atom, Z_force_pair
geometry latent + force latent → trainable fusion → Z_cond_atom, Z_cond_pair
```

- F_t는 mdCATH의 실제 현재 heavy-atom force다. 구조로부터 예측한 μ/logvar나 predicted-force latent로 대체하지 않는다.
- atom-level input/output을 유지한다. residue force sum/torque만으로 바꾸지 않는다.
- Stage 3F는 본 실험에서 Stage 4의 transition loss를 통해 학습된다. 이번 구현 단계에는 학습 가능한 모듈·테스트만 완성한다. full force-autoencoder pretraining이나 teacher/student를 새로 추가하지 않는다.
- Z_force는 `E_F(geometry, actual force)`라는 입력 출처가 명확한 latent다. 그 모든 채널이 순수 물리량이거나 lossless force 표현이라고 주장하지 않는다.
- 기존 코드가 이미 해당 기능을 구현했다면 중복 구현 없이 연결하고 테스트하라. 500-domain rotation은 이전 구현을 그대로 사용한다.

## 2. 시작 점검

`AGENTS.md`, git status 및 아래 handoff와 실제 코드를 읽는다.

- `docs/feasibility/actual_force/01_stage012_handoff.md`
- `docs/feasibility/actual_force/02_stage3g_handoff.md`

확인할 것: batch/force 단위·normalizer·rotation convention, GeometryCondition/GeometryLatents, checkpoint, atom/pair irreps, graph IDs, 기존 e3nn block의 zero-norm 안전성.

어떤 module/config를 재사용하는지 먼저 짧게 정리한 뒤 구현한다. 그림만 보고 state_dict 차원을 추정하지 않는다.

## 3. ActualForceEncoder 설계

논리적 API:

```text
force_condition = actual_force_encoder(
    geometry_condition,
    normalized_force,       # [B,N,3] / packed, force at t only
    force_mask
)
```

입력:

- current atom state G_t; scalar/vector/axial/tensor irreps를 그대로 유지.
- current X_t, atom types, covalent/spatial edges, current atom/residue IDs.
- normalized F_t: polar vector `1x1o`.
- force magnitude: invariant scalar `0e`; magnitude는 최종 선택한 actual/zero/shuffled force에서 계산한다.
- 필요한 온도 정보는 기존 condition에서 받되 future coordinate·future force·target loss 정보를 입력하지 않는다.

기본 구현:

1. actual force의 1o vector channel을 equivariant projection으로 feature에 넣는다. force vector를 scalar MLP에 xyz별 일반 숫자로 넣지 않는다.
2. existing safe e3nn message-passing block을 재사용해 기본 2 blocks, 필요 시 config로 3 blocks를 지원한다. default l_max≤2 범위에서 기존 convention을 유지한다.
3. atom output은 Stage 3G atom latent와 같은 irreps로 projection한다. 그림 기준 `64x0e+8x1o+4x1e`이며 실제 계약을 우선한다.
4. pair output은 같은 current graph edge에 대해 Stage 3G pair contract와 일치시킨다. 32D invariant인 경우 force norm, force–relative-direction dot product, force–force dot product 등 invariant contraction을 사용할 수 있다. 좌표 xyz를 arbitrary scalar projection하지 않는다.
5. learned pair feature를 실제 pair force나 force-field의 유일한 분해라고 명명하지 않는다.
6. 모든 feature는 atom-level로 유지한다. residue context는 추가 맥락일 뿐, 원자별 latent를 대체하지 않는다.

출력 `ForceCondition`:

- `force_atom_latent`: `[B,N,D_Z]` 및 irreps.
- `force_pair_latent`: `[E,D_pair]`, `pair_edge_index`, available mask, pair 타입.
- atom/sample IDs 및 source gauge.
- logging 전용 force_mode/provenance는 model feature와 분리한다.

힘은 current X_t와 동일한 좌표계의 global vector로 e3nn에 입력하는 것을 기본으로 한다. 기존 local-frame 구현을 재사용한다면 local components를 다시 global vector로 해석하지 않도록 명시적 변환/테스트가 필요하다. force는 병진하지 않는다.

## 4. ForceFusionAdapter

기존 Stage 4의 atom/pair latent 차원을 보존한다.

```text
Z_cond_atom = Z_geo_atom + gate_atom * equivariant_projection(Z_force_atom)
Z_cond_pair = Z_geo_pair + gate_pair * compatible_projection(Z_force_pair)
```

- atom projection은 e3nn.Linear 등 irreps-compatible 연산을 쓴다. 0e/1o/1e/2e를 일반 Linear로 임의 혼합하지 않는다.
- gate는 invariant 0e feature에서 생성한다. 각 irrep copy 안의 2l+1 성분에는 같은 scalar gate를 곱한다. xyz별 서로 다른 gate로 equivariance를 깨지 않는다.
- 기본 gate는 작지만 0이 아닌 값(예: sigmoid output 약 0.1)으로 시작하도록 설정한다. gate와 projection을 동시에 모두 0으로 초기화해 force encoder gradient를 차단하지 않는다.
- gating은 학습 안정화 수단이며 실제 활용 여부는 gradient·latent/output sensitivity·대조군으로 검증한다.
- pair fusion은 directed atom-pair ID를 맞춰 수행한다. 서로 다른 edge 행을 단순 더하지 않는다.
- `force_enabled=false`일 때는 geometry latent를 정확히 반환한다. 이 bypass는 HF-Geo용이며, HF-ZeroForce의 동작과 다르다.
- main output에는 predicted μ/logvar를 포함하지 않는다.

## 5. Ablation 모드 — 입력 교체만으로 일관되게 제어

| 모드 | Stage 3F에 들어가는 힘 | branch 사용 |
|---|---|---|
| `geo` | 없음 | bypass; 최소 baseline |
| `zero` | 현재 atom shape의 정확한 0 vector | 동일 encoder/fusion 사용 |
| `actual` | same-time 실제 F_t | 동일 encoder/fusion 사용 |
| `shuffled` | matched donor F_tprime | 동일 encoder/fusion 사용 |

`zero/actual/shuffled`는 class, width, layer, initialization 정책이 같고 force 선택만 달라야 한다. force magnitude·파생 edge feature도 바뀐 force에서 다시 만든다. zero/shuffled branch에 actual force magnitude가 남으면 누수다. mode label이나 donor ID를 학습 feature로 주입하지 않는다.

HF-ZeroForce를 추가하는 이유: Stage 3F가 geometry도 입력받으므로 force=0이어도 추가 geometry 처리 용량이 생긴다. actual이 minimal HF-Geo만 이기는 것으로 force 효과를 판정하지 않는다.

## 6. Shuffled-force 공급 연결

dataset hook/adapter는 Stage 0의 기존 data/chunk pipeline 위에 최소한으로 추가한다.

- donor는 같은 split, 같은 domain, 같은 temperature, 같은 topology/atom mapping에서 선택한다. 다른 replica를 우선 고려하되 데이터가 없는 경우 명시적 시간 gap을 둔다.
- 동일 replica에서 donor는 input history 및 target 구간과 겹치지 않게 한다. minimum gap을 config로 선언하고 선택 정책·실제 gap을 기록한다.
- validation/test donor는 고정 manifest로 재현한다. train-only 통계를 사용하고 다른 split의 donor를 쓰지 않는다.
- donor는 미래 정답 근처의 force를 제공하는 경로가 되어서는 안 된다. 유효 donor가 없으면 해당 pair를 모든 대조군에서 공통 제외하거나 명시적으로 실패한다. 조용히 actual로 fallback하지 않는다.
- raw lab-frame F_tprime을 그대로 쓰면 global orientation만 깨지는 약한 대조군이 될 수 있다. 원자별 대응과 함께 donor residue frame → current residue frame으로 transport하는 deterministic 정책을 기본으로 구현한다: `F_donor_to_current[a] = R_current[i] R_donor[i]^T F_donor[a]` (column-vector convention일 때).
- frame은 해당 시점의 N–CA–C에서 계산한다. donor geometry는 transport에만 사용하고 model condition으로 전달하지 않는다. degenerate/missing frame을 조용히 통과시키지 않는다.
- 이후 current sample augmentation rotation을 똑같이 적용한다. norm/scaling·mask는 actual과 같아야 한다.
- 이 shuffle도 정확한 conditional independence 검정은 아니므로, 결과 해석에서 “인과적 force 기여 증명”이라고 하지 않는다.
- 500-domain chunk 내부 해당 domain의 data handle을 재사용한다. donor 때문에 전체 데이터를 materialize하거나 새 다운로드 경로를 만들지 않는다.

## 7. 학습/추론 경계

- projection + Stage 1/2 + Stage 3G는 common checkpoint에서 frozen/eval.
- Stage 3F + fusion은 trainable. full training은 다음 Stage 4에서 진행한다.
- sample별 actual-force condition은 X_t,F_t에서 한 번 계산한다. flow time s나 noisy X_s를 encoder 입력으로 추가하지 않는다.
- 후속 ODE 평가마다 force branch를 재실행/재샘플링하지 않는다. 단, minibatch마다 업데이트되는 trainable encoder를 영구 feature cache로 고정하면 안 된다.
- standalone force reconstruction loss는 기본 off. 테스트용 readout을 쓰면 diagnostic이며 transition 성능 증거가 아님을 명시한다.

## 8. 테스트와 완료 기준

1. geometry 고정·F_t 변경 시 force latent가 달라지고 geometry latent는 불변.
2. differentiable test objective에서 force input, encoder, fusion으로 finite nonzero gradient가 흐름. mock objective를 과학적 성능 평가라고 부르지 않는다.
3. joint rotation equivariance, translation invariance, atom permutation, directed edge reorder 테스트.
4. `force_enabled=false`가 원래 geometry latent와 정확히 같음. `zero` 모드는 bypass와 구별됨.
5. zero/actual/shuffled의 동형 모듈·파라미터 수, normalized force/magnitude/derived feature 교체가 일관됨.
6. zero force, large finite force, empty edges, masked atoms, zero vector norm에서 forward/backward finite.
7. donor의 domain/T/split/atom IDs, 시간 gap, rotation transport, resume 재현성 테스트.
8. legacy predicted μ/logvar 및 x_future를 바꿔도 Stage 3F/fusion 출력이 변하지 않음.
9. 출력 tensor·mask·device·irreps가 Stage 3G 계약과 호환됨.

완료 후 `docs/feasibility/actual_force/03_stage3f_handoff.md`에 실제 파일/API/config, dimensions, gate 정책, shuffle 계약, tests, 미해결 사항을 기록한다. 긴 학습 없이 bounded smoke까지만 실행하고 Stage 4 연결 준비 여부를 보고한다.

참고: force polar vector 및 irreps-aware operations의 기준은 [e3nn 공식 문서](https://docs.e3nn.org/en/stable/api/o3/o3_irreps.html)를 따른다.
