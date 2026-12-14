# Prompt 4 — HeavyFlow actual-force feasibility: Stage 4 통합·학습·평가 harness

당신은 현재 HeavyFlow 저장소의 actual-force feasibility를 구현하는 coding agent다. 앞선 Stage 0·1·2, Stage 3G, Stage 3F 및 fusion 구현을 실제 Stage 4 rectified-flow decoder에 연결하고 공정한 ablation 학습·평가 harness를 완성하라.

코드/테스트와 짧은 smoke까지만 실행한다. 사용자 승인 없이 전체 training sweep, 대량 데이터 다운로드, upstream 재학습, checkpoint overwrite를 시작하지 않는다.

## 1. 먼저 확인할 것

- `AGENTS.md`, git status, 기존 Stage 4 trainer/sampler/tests.
- `docs/feasibility/actual_force/01_stage012_handoff.md`
- `docs/feasibility/actual_force/02_stage3g_handoff.md`
- `docs/feasibility/actual_force/03_stage3f_handoff.md`
- existing 500-domain chunk manager와 optimizer/scheduler/resume 연결 상태.
- 기존 RF parameterization, input/noise coordinate scale, endpoint target, graph rebuilding, Heun의 실제 호출 수, geometry loss 정의, mixed-precision 안전성.

각 단계의 계약이나 checkpoint가 맞지 않으면 조용히 dummy/zero/random으로 대체하지 않는다. 연결 불일치를 고치거나 필요한 입력을 명시한다.

## 2. 통합 아키텍처

```text
X_history, sequence, T
  → frozen projection + Stage 1/2
  → G_t, C_res
G_t → frozen Stage 3G → Z_geo_atom, Z_geo_pair
G_t, X_t, selected F_t → trainable Stage 3F → Z_force_atom, Z_force_pair
Z_geo + Z_force → trainable fusion → Z_cond_atom, Z_cond_pair

ConditionBus = {G_t, C_res, Z_cond_atom, Z_cond_pair, pair IDs/masks, T, lag}
(X_s, flow time s, ConditionBus)
  → existing e3nn flow decoder
  → per-atom vector field v_theta
  → existing ODE sampler
  → future heavy-atom sample
```

- main experiment bus에서 기존 `mu_pred`, `logvar_pred`를 제거한다. legacy predicted-force run은 별도 opt-in이다.
- bus는 X_t와 실제 F_t로 만드는 조건이지 future target에서 만드는 latent가 아니다.
- 그림 기준 e3nn decoder 6 blocks 및 injection layers 0,2,4를 유지한다. 실제 코드와 다른 점을 기록하고 검증 없이 architecture를 바꾸지 않는다.
- atom condition에는 irreps-aware projection, scalar gating을 사용한다. vector/axial channels를 일반 scalar concatenation MLP로 처리하지 않는다.
- 모든 arms에서 decoder 크기·조건 주입 위치·noise distribution·손실·sampler·좌표 gauge가 같아야 한다.
- 별도 PLaTITO clone, 새로운 transformer, teacher/student, force predictor를 이번에 추가하지 않는다.

## 3. Flow 학습과 target 누수 방지

기존 direct-velocity rectified flow가 다음 정의를 쓴다면 그대로 유지한다.

```text
epsilon ~ base distribution in model coordinate units
s ~ Uniform(0,1)
X_s = (1-s)*epsilon + s*X_future
u_target = X_future - epsilon
v_pred = decoder(X_s, s, condition_bus)
L_RF = masked mean squared error(v_pred, u_target)
```

- 기존 model이 x1 prediction 등 다른 parameterization이면 실제 vector-field 변환까지 확인하여 일관되게 유지한다. 이 프롬프트의 식만 보고 loss/ODE 부호·scale을 바꾸지 않는다.
- RF training의 X_s에 target이 들어가는 것은 정상이다. 반면 condition bus, current graph, force encoder, sequence/history feature에 target이 들어가면 누수다.
- per-atom mask로 정규화하되 domain 길이가 loss를 지배하지 않도록 기본은 sample별 valid-atom 평균 후 batch 평균이다. 기존 방식과 다르면 모든 arms에 같은 설정을 적용하고 기록한다.
- current-only geometry 기반 centering/rotation 규약과 force transform을 Stage 0에서 그대로 받아 쓴다. sampling API는 x_future 없이 동작해야 한다.
- main loss는 `L_RF + lambda_geom * L_geom`. 모든 arm에서 lambda와 geometry loss를 같게 유지한다.
- geometry penalty는 의미 있는 endpoint estimate/기존 valid target에 적용한다. 일반 noisy X_s에 정상 bond length를 강제하지 않는다. direct-velocity RF에서 사용하는 경우 endpoint estimate는 `X_hat1 = X_s + (1-s)*v_pred`로 명시하고 실제 기존 구현과 비교한다.
- F_t는 이 실험의 입력이다. 주 실험에 force prediction NLL, teacher distillation, future-force target을 새로 추가하지 않는다.
- Flow time s는 생성 ODE 시간이고 lag는 ns 단위 물리적 예측 간격이다. 둘을 같은 embedding/단위로 취급하지 않는다.

## 4. Current pair latent와 noisy graph 정합

Stage 3G/3F pair latent는 X_t graph에 있고 decoder graph는 X_s에서 바뀐다.

- Stage 3G handoff의 stable `(sample, src_atom, dst_atom)` lookup을 사용한다.
- 공통 edge에는 현재의 pair latent를 주고 새 edge에는 zero plus available mask를 준다. actual/zero/shuffled/geo에서 같은 lookup 정책을 쓴다.
- 현재 pair graph와 noisy graph의 row number를 직접 대응시키지 않는다. directed reverse edge 처리와 batch boundary를 검사한다.
- graph geometry/direction은 X_s에서 재계산하되, actual-force vector latent의 저장 gauge는 current 조건과 일관되게 유지한다. local-frame decoder라면 매 평가 시 올바른 basis 변환만 수행한다.
- 실제 force는 X_s에서 계산하거나 갱신하지 않는다. 같은 원자 ID에 붙은 외부 조건이다.
- pair conditioning coverage(현재 graph와 매칭되는 비율)를 flow time별로 logging한다. 낮다고 임의로 cutoff/graph를 바꾸지 않는다.

## 5. 비교할 네 arm

| 실험 | Stage 3F 입력 | Stage 3F/fusion | 의미 |
|---|---|---|---|
| `HF-Geo` | 없음 | bypass | 최소 geometry-input 기준선 |
| `HF-ZeroForce` | 정확한 zero force | 학습 | 추가 geometry 처리 용량 통제 |
| `HF-ActualForce` | same-time 실제 F_t | 학습 | main oracle |
| `HF-ShuffledForce` | matched/transported donor force | 학습 | 시점 정합성 통제 |

핵심 비교는 Actual vs Zero와 Actual vs Shuffled다. Geo는 더 작은 reference baseline이며 모든 arm이 완벽하게 parameter-matched라고 주장하지 않는다. Zero/Actual/Shuffled는 encoder·fusion·decoder 구조와 총/trainable parameter 수가 같아야 한다.

- 모든 arm의 projection/Stage 1/2/3G는 **동일 common checkpoint에서 freeze/eval**.
- 이 upstream이 force supervision으로 사전학습됐다면 명시한다. 측정 대상은 common pretrained representation에 실제 force를 추가로 관측했을 때의 이득이다.
- decoder 초기 가중치와 optimizer/scheduler 초기 상태는 비교 seed마다 공통으로 맞춘다. compatible common geometry-only decoder warm-start가 있으면 모든 arm에 동일하게 적용한다. main default는 같은 seed의 신규 decoder 초기화다.
- Actual arm만 더 오래 학습하거나 trained Geo를 Actual에만 warm-start하지 않는다. warm-start 별도 실험이면 모든 arm의 추가 compute를 맞춘다.
- zero/shuffled에서도 actual magnitude·actual donor relation이 다른 route로 들어가지 않게 한다. mode ID는 metadata이지 learned feature가 아니다.
- `HF-PredictedForce`는 optional secondary benchmark로 config만 제공 가능하다. actual-feasibility의 필수 통과 조건으로 넣거나 자동 대규모 실행하지 않는다.

## 6. 학습 설정 및 500-domain rotation

- Stage 0에서 연결한 existing chunk rotation 사용, `chunk_size_domains=500` 고정. 소규모 smoke pool은 min(500, available domains)로 동작한다.
- active chunk 교체에도 model/optimizer/scheduler/GradScaler 상태를 유지한다. domain chunk와 batch size는 별개다.
- chunks 순서, domain/temperature/replica sampling, sample budgets, lag distribution을 모든 arm에서 동일하게 재현한다.
- RNG는 data/noise/s/donor/model-init 용도를 분리하여 force branch 연산 수 차이가 sample 순서를 바꾸지 않게 한다. validation의 sample IDs와 noise/s seeds는 고정한다.
- paired evaluation에서 동일 initial Gaussian noise와 같은 targets를 사용한다. dropout 등까지 완전 bitwise 동일해야 한다고 과장하지는 않는다.
- force normalizer는 train-only fitted 통계를 그대로 로드한다. chunk마다 fit하지 않는다.
- batch는 GPU memory profile에 맞춰 atom budget 또는 기존 batch sampler를 재사용한다. global/local batch, gradient accumulation, 실제 optimizer updates를 로그에 남긴다.
- full-pool cycles, exposure/sample 수, steps, wall time, peak VRAM, chunk loading 시간을 기록한다. epoch 숫자만으로 compute를 비교하지 않는다.
- frozen upstream은 chunk 한정 cache가 가능하나 weight/graph/normalizer/gauge/sample ID로 검증한다. rotation augmentation을 하면 equivariant tensor도 회전시켜야 한다. 불확실하면 cache를 사용하지 않는다.
- trainable Stage 3F/fusion 출력을 step 간 stale cache로 재사용하지 않는다.

checkpoint에는 arm, weights, optimizer/scheduler/scaler, all RNG streams, chunk/sampler consumption state, split/normalizer/provenance hashes, hyperparameters, upstream hashes를 저장한다. resume mismatch를 즉시 탐지하고 silently fresh-start하지 않는다.

## 7. Sampling·평가 범위

- 실제 held-out trajectory의 `(X_history, F_t)`에서 시작해 `X_(t+lag)` ensemble을 생성하는 **anchored one-step** 평가만 기본으로 지원한다.
- `one-step`은 예측 호출 1회를 뜻한다. lag=1 ns뿐 아니라 2/4/8 ns endpoint도 직접 예측할 수 있다.
- actual force가 없는 생성된 frame에 reference trajectory의 다음 force를 붙여 rollout하지 않는다. 새 solvent/full-system force 계산 또는 검증된 force 생성 경로가 없는 한 autonomous oracle rollout은 차단한다.
- CK, 장시간 kinetics, equilibrium stationary distribution을 이번 결과에서 입증했다고 보고하지 않는다.
- base noise에서 시작해 기존 Heun sampler를 재사용한다. `20 steps`와 NFE를 구분해 실제 solver 호출 수를 기록한다. solver 교체는 주 실험에 포함하지 않는다.
- condition은 샘플당 한 번 만들고 ODE 동안 고정한다. shape/mask/atom IDs를 보존한다.
- 동일 조건에서 여러 noise seed로 K개 생성하며 K는 모든 arm에서 같다. pilot의 예시 K=16, seed 3개는 제안 설정이며 비용 측정 후 조절한다.

### 7.1 지표

필수:

1. held-out masked RF loss: 동일 pair·s·noise로 비교. 이것이 endpoint likelihood나 정확한 thermodynamic metric은 아님을 명시한다.
2. globally aligned heavy-atom RMSD와 backbone RMSD, side-chain torsion error를 보조로 기록. local residue-frame RMSD만 쓰면 전체 움직임을 놓치므로 단독 판정하지 않는다.
3. ensemble 평가에는 fixed structural feature space에서 energy score 같은 proper distributional score를 포함한다. 가능한 feature 예: 고정된 atom-pair distance 집합, torsion sin/cos. pair 선택/scaling은 train-only 또는 topology만 사용하여 사전에 고정한다.
4. energy score 구현 시 독립 생성샘플 pair의 U-statistic을 사용한다: `mean_k ||phi(x_k)-phi(y)|| - sum_(k!=j)||phi(x_k)-phi(x_j)|| / (2*K*(K-1))`. K>=2, mask/feature scaling 고정. 선택 feature에서의 점수이며 full-coordinate 분포의 완전한 식별을 보장하지 않음을 명시한다.
5. bond/angle/chirality/clash, diversity, endpoint motion scale. best-of-K RMSD나 target coverage만 좋아지는 경우 과도한 분산일 수 있으므로 단독 성공 기준으로 쓰지 않는다.
6. 동일 current state의 독립 reference future가 여러 개 없는 경우, 단일 future target에 대한 scores를 여러 held-out start state에 평균한다. 한 trajectory의 인접 frame들을 동일 조건의 독립 ensemble로 가장하지 않는다.
7. domain·temperature·lag별 집계, seed별 값, domain 단위 paired differences/cluster bootstrap CI. correlated frames를 독립 표본으로 간주해 유의성을 부풀리지 않는다.

주 판정 metric은 학습 전에 config에 고정한다. Actual이 Zero/Shuffled보다 endpoint distributional score에서 개선되고 구조적 유효성·분산이 유지되는지 본다. RF loss만 감소했다고 성공이라고 하지 않는다.

음성 결과는 “이 frozen backbone·encoder·lag·학습 예산에서 이득을 검출하지 못함”으로 한정한다. force에 본질적 정보가 없다고 결론내리지 않는다. Oracle 비교도 일반적인 이론적 상한이나 인과효과 증명은 아니다.

## 8. 필수 검증 및 bounded smoke

1. end-to-end train step: actual branch와 decoder에 finite gradient, frozen upstream에 업데이트 없음.
2. zero/shuffled도 별도 training forward/backward가 되고 target/actual-force 누수가 없음.
3. fixed geometry·noise·s에서 force 변경에 대한 condition/vector-field sensitivity. sensitivity만으로 예측 유효성을 입증하지 않는다.
4. x_future 없이 sampling 가능. target 변경이 condition bus에 영향을 주지 않음.
5. joint rotation·translation·permutation 테스트, fixed noise도 같은 회전으로 변환하여 생성 equivariance 검사.
6. evolving graph에서 pair-ID lookup, absent edge mask, reversed edge, cross-batch 차단.
7. all-zero vector/padding/empty-edge forward/backward 및 finite-loss test. device/dtype mismatch, stale cache 검사.
8. small fixture 2회 이상 chunk 교체, optimizer 지속, save/resume의 sample/chunk/RNG 재현.
9. capacity counts와 common checkpoint hashes를 검증. 본 실험 split에 upstream test-domain 노출이 있으면 exploratory로 표시하고 formal 일반화 결론을 막는다.
10. bounded smoke: 각 arm 1–5 optimizer updates와 극소수 sampling. 이 smoke 결과를 feasibility 성능 결론으로 보고하지 않는다.

## 9. 실행 순서와 산출물

사용자가 별도로 실행할 수 있도록 실제 저장소 entrypoint로 명령을 제공한다.

1. preflight 및 normalizer/checkpoint/provenance 검증.
2. 4-arm smoke.
3. lag=1 ns pilot: 동일 domain pool, seed/budget로 Geo/Zero/Actual/Shuffled 학습·평가.
4. pilot 결과와 데이터/condition/gradient 검증 후 multi-lag `[1,2,4,8]` ns 실험. 자동으로 시작하지 않는다.

산출물:

- 최소 변경 Stage 4 adapter, arm configs, existing chunk 기반 train/resume/eval entrypoints.
- 테스트 및 `docs/feasibility/actual_force/04_stage4_handoff.md`.
- handoff에는 실제 실행 명령, trainable/frozen matrix, tensor/irreps 계약, hashes, metrics 정의, test pass/fail/not-run, 남은 blocker를 포함한다.
- 최종 보고: 구현 완료 여부와 실제 smoke 결과만 먼저 요약한다. 장시간 실험을 수행하지 않았다면 명확히 말한다.

참고: flow matching은 생성 경로의 vector field를 학습하는 것이며 물리적 atomic-force 적분과 다르다. [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
