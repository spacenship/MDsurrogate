# HeavyFlow v4: Force MSE + Flow Loss end-to-end 공동학습 구현 프롬프트

## 목표

저장소 `/data1/miplab/wjyang/MDsurrogate`에서 HeavyFlow v4의 Stage 3 force 학습과 Stage 4 flow decoder 학습을 하나의 end-to-end 학습 경로로 연결하라. 설명이나 계획으로 끝내지 말고 코드·설정·필요한 검증·실행 안내까지 완성하라.

현재 기본 Stage 4는 upstream을 고정하고 decoder만 학습한다. 원하는 동작은 **동일한 training step에서 force MSE와 flow loss를 함께 계산하고, 두 loss가 허용된 경로로 upstream을 업데이트하는 joint training**이다. 단순히 freeze 설정만 false로 바꾸거나, force MSE를 제거한 채 flow loss만으로 fine-tuning하는 것으로 대체하지 마라.

ESM-C 사전학습 본체는 기존 프로젝트 방침대로 frozen 상태를 유지한다. 학습 가능한 ESM projection, context encoder 전체, physics predictor, force mean head, flow decoder는 joint 모드에서 첫 optimizer step부터 학습한다. 분산 전용 head/branch는 이번 MSE 학습에서 제외한다. 별도의 upstream freeze 기간이나 필수 Stage 3 사전학습 단계를 넣지 마라.

## 1. 먼저 실제 코드와 실행 계약을 확인하라

저장소의 AGENTS.md와 현재 working tree 변경을 확인하고, 사용자 변경·기존 실행·기존 checkpoint를 보존하라. 아래 위치는 사용자 보고 기준이므로 실제 함수와 호출부를 확인한다. line 번호는 달라질 수 있다.

- `configs/heavy_flow/stage4.yaml`: `freeze_upstream: true` 설정.
- `src/force_md/heavy_flow/sampler.py`: context encoder·physics predictor·force head freeze, train/eval 및 forward 경로.
- `src/force_md/heavy_flow/checkpoint.py`: architecture 및 force-trained 상태 검사.
- `experiments/heavy_flow/train_flow.py`: Stage 4 초기화, upstream checkpoint 요구, optimizer와 training loop.
- Stage 3 trainer, force head/loss/normalizer, flow decoder/loss, 데이터 pair sampler/collate 및 checkpoint 저장·resume 코드.

현재 확인된 구형 checkpoint의 architecture는 `heavy_flow_v2_geometry_context_pair_messages`다. GPU4 Stage 4 파일은 step 1 smoke checkpoint이고 v4 architecture metadata가 없다는 사용자 보고가 있다. 이를 v4용 학습 완료 checkpoint라고 가정하지 마라.

현재 v4의 실제 architecture 이름과 config를 코드에서 확인하라. v2의 atom refiner 경로와 v4의 Cα refiner 경로를 섞지 마라. 이번 변경은 학습 연결이 목적이므로, graph topology·refiner 종류·hidden irreps·decoder의 flow formulation을 임의로 교체하지 마라.

먼저 아래 항목을 짧게 기록한 뒤 구현을 계속하라.

1. 현재 Stage 4에서 gradient가 끊기는 정확한 위치.
2. decoder가 실제 소비하는 conditioning 목록: context, atom/pair physics latent, predicted force/variance 등.
3. 기존 flow objective, source/target 시점, flow interpolation time의 의미.
4. 현재 force head의 단위 계약 및 normalizer 변환 위치.
5. joint 데이터에 source-frame GT force를 제공할 수 있는지.

## 2. 학습 목적과 gradient 계약

기호를 다음처럼 구분한다.

- `c_t`: source 시점 t까지의 구조 이력, 서열, 온도 등 관측 조건.
- `h_t = ContextEncoder(c_t)`.
- `Z_t = PhysicsPredictor(h_t, source_geometry)`.
- `mu_t = ForceMeanHead(Z_t)`. GT와 비교하는 force 출력은 평균 벡터이며, 분산은 이번 force objective에 포함하지 않는다.
- `q_tau`: 기존 flow formulation이 정의하는 interpolation/noise state. `tau`는 flow time이며 물리 시점 t와 혼동하지 않는다.
- `v_pred = FlowDecoder(q_tau, tau, conditioning=(h_t, Z_t, ...))`.

기존 구현이 이미 특정 출력·좌표계·frame representation을 사용하면 그것을 유지한다. 위 수식은 계약 설명이며 새 flow target을 발명하라는 지시가 아니다.

총 loss:

`L_total = lambda_flow * L_flow + lambda_force * L_force`

두 계수는 joint 기본 설정에서 모두 양수로 두며 첫 training step부터 두 목적을 적용한다. 기존에 필수적인 mask/geometry regularizer가 있다면 보존하고 별도 항과 계수로 기록하되, 새로운 auxiliary loss는 근거 없이 추가하지 마라.

gradient 기대값:

| 파라미터 | Force MSE로부터 | Flow loss로부터 |
|---|---|---|
| ESM-C frozen 본체 | 없음 | 없음 |
| Trainable sequence projection/context encoder | 있음 | 있음 |
| Physics predictor의 decoder-consumed latent 생성 경로 | 있음 | 있음 |
| Force mean head | 있음 | decoder가 mean을 실제 사용하면 있음; 사용하지 않으면 불필요 |
| 분산 전용 head/branch | 없음; frozen 및 optimizer 제외 | 없음; 예측 분산을 conditioning으로 사용하지 않음 |
| Flow decoder | 없음 | 있음 |

**Flow loss가 context encoder로만 흐르고 physics predictor를 우회하는 상태는 joint 연결 성공으로 인정하지 않는다.** `L_flow -> Z_t -> physics predictor` 경로가 실제로 살아 있어야 한다.

단, decoder가 사용하지 않는 axial/scalar/pair 출력 branch의 모든 파라미터에 flow gradient를 강제하지는 마라. 실제 소비 관계를 보고하고, 필요한 경로를 확인한다. 현재 decoder가 Z_t를 실제 사용하지 않는다면 기존 설계와 equivariance를 보존하는 최소 conditioning 연결을 구현하고 이유를 설명하라. gradient test 통과만을 위해 사용하지 않는 latent를 loss에 형식적으로 더하지 마라.

## 3. Training mode와 초기화 경로

기존 frozen Stage 4 경로는 baseline 및 호환성 용도로 보존하고, 별도의 명시적인 joint 모드를 추가하라. 저장소 관례에 따라 `stage4_joint.yaml` 또는 동등한 전용 설정을 제공한다.

지원할 경로:

1. **Joint from scratch — 기본 제공:** v4 upstream과 decoder를 새로 초기화하고 두 loss를 함께 학습. force-trained Stage 3 checkpoint는 필수 아님.
2. **Joint initialization from compatible v4 Stage 3:** 사용자가 호환되는 checkpoint를 명시하면 upstream weights와 normalizer를 불러오고 decoder를 초기화. upstream도 첫 step부터 trainable. 이는 weight initialization이지 joint resume가 아님.
3. **Joint resume:** 같은 architecture 및 joint training 계약의 checkpoint에서 모델·optimizer·scheduler·AMP 상태·global step·normalizer 등 필요한 상태를 복구.
4. **Legacy frozen Stage 4:** 기존의 force-trained upstream 요구와 frozen 동작 유지.

`init_upstream_checkpoint`와 `resume_joint_checkpoint`의 의미를 분리하고 충돌하는 설정은 명확히 실패시킨다. Joint scratch가 허용됐다는 이유로 architecture compatibility 검사를 전체적으로 없애지 마라.

- v2 weights를 v4에 `strict=False`로 조용히 흘려 넣지 마라.
- Architecture 이름을 덮어써서 구형 checkpoint를 새 버전처럼 위장하지 마라.
- 이번 범위에서 자동 v2 migration은 구현하지 않는다. 명시적 오류와 v4 scratch 시작 경로를 제공한다.
- Force-trained 요구는 frozen Stage 4와 joint 모드의 목적에 맞게 분리한다. Joint scratch를 허용하기 위해 해당 상태를 거짓으로 true로 만들지 마라.
- 기존 v4 init 로더가 수행하던 의미 있는 model/config/normalizer 검증은 보존한다.
- checkpoint load나 model.train()이 freeze 설정을 다시 덮어쓰지 않도록 최종 상태를 확인한다.

## 4. Upstream 고정 및 gradient 차단 제거

Joint mode에서 다음을 전체 호출 경로에 걸쳐 점검하라.

- `requires_grad_(False)` 및 optimizer에서의 upstream 누락.
- `torch.no_grad()`, `torch.inference_mode()`, `detach()`, `detach_()`.
- dataclass/dict 변환 중 `.cpu()`, NumPy 변환, tensor 재생성 등으로 생기는 graph 단절.
- frozen-only forward 또는 cached context/physics latent를 사용하는 우회 경로.
- nested `.eval()`/`.train()` override. eval 자체는 autograd 차단이 아니므로 gradient 문제와 dropout 문제를 구분한다.

Frozen ESM 본체만 eval/no_grad 또는 embedding cache 사용을 유지한다. ESM projection은 cache 이후 trainable 경로에서 실행한다. Trainable context/physics 출력의 영구 cache는 joint mode에서 사용하지 않는다. Raw geometry, topology와 frozen ESM cache는 유지할 수 있다.

Training forward에서는 source condition의 h_t, Z_t를 **한 번 계산해 force head와 decoder가 공유**하도록 구성하라. 기존 구조상 추가 recomputation이 필요하면 이유를 명시하고 불필요한 중복은 없애라.

Sampling 전용 no_grad/ODE rollout API와 training용 differentiable conditioning API를 구분한다. 추론 API의 no_grad를 무조건 제거해서 inference 메모리를 늘리지 마라. Joint flow training을 위해 불필요하게 전체 sampling rollout을 역전파하지 말고 기존 flow-matching training objective를 사용한다.

Discrete neighbor selection의 no_grad는 필요한 경우 유지한다. 선택된 edge의 기하 계산과 neural feature path에 필요한 미분이 보존되는지 확인한다.

## 5. Force supervision과 데이터 정합성

Joint batch는 기존 flow source/target pair에 **source 시점 t의 GT atomic force**를 정확히 연결해야 한다.

- 같은 domain, trajectory, temperature/replica, source frame, atom mapping의 force를 사용한다.
- 미래 target frame의 force나 flow interpolation state의 force를 source force 대신 사용하지 마라.
- GT force는 force loss target으로만 사용하며 decoder conditioning이나 physics predictor 입력에 주입하지 않는다.
- 미래 구조는 기존 flow target/interpolation 구성에만 쓰고 h_t/Z_t 생성으로 누출시키지 않는다.
- Heavy-atom filtering, packed/dense mapping, padding mask, residue mapping, periodic/alignment 전처리를 일치시킨다.
- Rotation augmentation이나 frame alignment로 source 좌표를 회전했다면 force vector도 같은 회전으로 변환한다. Translation은 force에 더하지 않는다.
- Flow target이 local frame/Cartesian 중 무엇인지 확인하고 두 objective의 좌표계를 문서화한다.
- 기존 loss target 생성에 prediction-dependent 경로가 있으면 의도된 미분인지 확인하고, conditioning의 detach와 supervision target 처리의 detach를 혼동하지 마라.

Force label이 없거나 mapping이 불일치하면 joint 기본 모드에서는 설명 가능한 오류를 낸다. Force loss를 조용히 0으로 대체하거나 배치를 전부 제외하지 마라. 기존 dataset이 지원하지 않으면 source force 로딩과 collate를 최소 변경으로 추가한다.

## 6. Loss와 단위 계약

**Force objective는 Gaussian NLL이 아니라 masked force MSE다.** 분산 가중 MSE, NLL, log-variance penalty를 함께 넣지 마라. 기존 MSE 구현이 있다면 아래 단위·reduction 계약과 일치하는지 검증하고 재사용한다.

Force scale a>0에 대해:

`F_norm = F_phys / a`

`mu_norm = mu_phys / a`

각 유효 원자 i의 component-mean squared error:

`e_i = sum_c (mu_norm[i,c] - F_norm[i,c])**2 / 3`

각 protein/sample b에서 유효 원자 평균을 낸 뒤, 유효 protein/sample의 평균을 낸다:

`L_force = mean_b( sum_i mask[b,i] * e[b,i] / sum_i mask[b,i] )`

즉 각 protein/sample의 비중을 같게 유지한다. 분모가 0인 sample 처리 및 모든 sample이 무효일 때 실패 정책을 명시한다. 전체 packed atom을 한꺼번에 평균해 큰 단백질에 더 큰 가중치를 주지 마라. 기존 Stage 3 reduction 관례와 비교하고, component 평균의 1/3을 명시해 vector squared norm과 혼동하지 않는다. Force RMSE도 이 component 기준으로 정의한다.

Head가 이미 normalized mean을 반환하면 loss에서 다시 나누지 마라. Head public API가 physical mean이면 loss에서 한 번만 normalize한다. 두 loss의 단위와 flow reduction을 기록하며 기존 flow objective의 sum/mean을 임의로 바꾸지 않는다.

### 분산 head 및 decoder uncertainty 처리

MSE에는 분산 학습 신호가 없다. 이번 joint-MSE 모드에서는 다음을 구현한다.

- Force mean head는 학습하되, 분산 전용 LayerNorm/Linear와 분산 전용 projection은 frozen 및 optimizer 제외. 분산 전용 여부는 실제 computational graph로 판단한다.
- Shared physics scalar/vector/axial representation은 force mean 또는 decoder가 사용하면 계속 학습한다. 분산 head 제외를 이유로 physics scalar 전체를 freeze하지 마라.
- 예측 분산을 decoder의 학습 가능한 conditioning으로 남기지 마라. Flow loss만으로 변하는 값을 calibrated force uncertainty라고 해석하지 않는다.
- 기존 decoder가 force variance를 사용하지 않으면 분산 계산을 생략한다. 반환 타입 호환성이 필요할 때만 명시적인 고정값을 제공한다.
- 기존 decoder가 variance/log-variance를 필수 conditioning으로 사용하면, 해당 입력에 **고정 normalized variance = 1.0 (normalized log-variance = 0.0)**을 기본값으로 제공하는 명시적 fixed-variance 모드를 추가한다. 이는 학습된 uncertainty가 아닌 API 호환용 상수다. 모델 tensor와 같은 device/dtype/shape 및 mask를 사용한다.
- 기존 인터페이스가 physical variance/log-variance를 요구하면 각각 `a**2`, `2*log(a)`로 변환하고, 이를 다시 소비할 때 중복 정규화하지 마라.
- 이 고정값은 force-uncertainty conditioning에만 적용하며, flow의 base noise/interpolation schedule/확률적 decoder의 본래 noise를 변경하지 않는다.
- 기존 frozen 또는 NLL 모드는 보존할 수 있지만 새 joint-MSE config와 로그에 NLL이 활성화되지 않도록 검증한다.
- Checkpoint와 평가 출력에 `force_objective=mse`, `uncertainty_mode=disabled/fixed`를 기록한다. 기존 variance weights가 로드돼도 MSE 모드에서 사용하지 않으며 calibrated uncertainty를 제공한다고 표시하지 마라.

Normalizer는 training split에서만 fit하며 실행 중 일관되게 고정한다. Joint scratch에서는 필요한 통계를 기존 streaming 방식으로 준비한다. V4 init/resume에서는 저장된 통계를 복구·검증하며 silent refit하지 마라. Scale 정의가 component RMS인지 vector RMS인지 실제 구현을 기록한다.

`lambda_force`, `lambda_flow`를 config로 노출한다. 우선 기존 flow coefficient를 보존하고 정규화된 component-mean force MSE에 명시적 양의 기본 계수를 둔다. 예를 들어 두 항의 계수 1.0은 초기 시험값일 뿐 최적값으로 주장하지 마라. Raw loss 크기만으로 균형을 판단하지 말고, 소규모 진단에서 공유 upstream에 대한 각 loss의 gradient norm도 기록한다. 초기 버전에는 GradNorm/PCGrad 등 별도 알고리즘을 추가하지 않는다.

## 7. Optimizer와 학습 step

공동학습 파라미터를 중복 없이 하나의 optimizer에 넣고 total loss에 대해 한 번 backward/step하는 구조를 우선 사용한다. 기존 trainer가 다른 구조를 요구하면 동일 의미를 보장하고 설명하라.

- ESM frozen body는 optimizer에서 제외.
- Trainable context/projection, physics predictor, force mean head, decoder를 모두 포함. 분산 전용 head/branch는 frozen 및 optimizer 제외. Shared scalar/axial feature까지 무조건 freeze하지 말고 실제 소비 경로에 따라 판단.
- 모듈 alias나 중첩으로 같은 파라미터가 두 group에 들어가지 않도록 parameter identity로 검증.
- Upstream LR와 decoder LR는 분리 설정 가능하게 하되 upstream LR 기본값은 0이 아니어야 함.
- 기존 AdamW/weight decay exclusion 정책이 있으면 유지.
- AMP에서는 기존 표준에 맞게 unscale 후 clipping을 적용하며, non-finite loss/gradient를 숨기지 않는다.
- Gradient accumulation과 scheduler step은 optimizer step 의미를 유지.
- optimizer.step() 이후 업데이트된 weights를 저장. Freeze 설정은 checkpoint를 불러온 뒤에도 기대대로 적용.

개념적 순서:

```python
# 실제 API 이름과 자료형은 저장소에 맞게 구현한다.
optimizer.zero_grad(set_to_none=True)
h_t, z_t = model.encode_condition(source_batch)  # joint에서는 graph 유지
force_mean = model.force_mean(z_t)  # 실제 기존 head API에 맞게 평균 출력만 사용
flow_pred = model.flow_decoder(flow_state, flow_time, h_t, z_t)
loss_force = masked_normalized_force_mse(force_mean, source_force, masks, normalizer)
loss_flow = existing_flow_loss(flow_pred, flow_target, masks)
loss_total = lambda_force * loss_force + lambda_flow * loss_flow
loss_total.backward()  # 실제 AMP/accumulation 경로에서는 기존 관례 적용
optimizer.step()
```

## 8. 설정, 기록 및 checkpoint

Joint config에는 다음 의미가 명시돼야 한다. 정확한 필드 이름은 기존 schema에 맞춰 선택하고 알 수 없는 key가 조용히 무시되지 않게 한다.

- joint training mode, `freeze_upstream: false`.
- ESM body frozen, trainable sequence projection.
- 양수 force/flow loss coefficients.
- Init checkpoint와 joint resume checkpoint의 별도 선택.
- Upstream/decoder LR, gradient clipping, accumulation, precision.
- Force supervision 필수 여부와 source-frame force 로딩.
- 실행 이름/출력 경로: 기존 Stage 3, Stage 4 산출물과 충돌하지 않음.

Checkpoint에는 전체 v4 upstream, force mean head, decoder weights 및 호환성에 필요한 head 상태와 training 상태를 저장한다. Metadata는 architecture/model config, training mode, force/flow objective 사용 여부, 각 objective의 실제 유효 optimizer update 기록, normalizer와 unit 계약, init provenance를 포함한다. 기존 force-trained 필드의 의미를 먼저 확인하고 schema 변화는 호환성 있게 처리한다.

**Scratch 모델이나 smoke-only checkpoint를 production-ready/force-trained로 위장하지 마라.** 실제 optimization 이력과 평가 readiness는 구분한다. 향후 frozen Stage 4가 어떤 joint checkpoint를 초기값으로 허용하는지 계약을 명시한다.

Logging:

- Unweighted/weighted flow loss, force MSE, total loss.
- Force MSE/RMSE/MAE(가능하면 normalized와 physical 단위), uncertainty 비활성/고정 모드. 분산 calibration 성능은 보고하지 않는다.
- Upstream/physics/force-mean-head/decoder gradient norm, 각 group LR, non-finite 여부.
- 저빈도 진단으로 Z_t 및 주요 scalar RMS. GPU tensor를 매 step 대량 CPU 복사하지 않는다.
- Flow-only/force-only 상세 gradient 검사는 매 training step에 추가하지 않고 별도 진단에서 수행.

## 9. 반드시 수행할 검증

구현을 복사한 테스트 대신, 의도한 joint 동작과 실패 조건을 검증하는 작은 테스트를 작성·실행하라. 아래에서 'nonzero gradient'는 module aggregate 또는 실제 소비 branch의 대표 파라미터로 확인하며 모든 원소가 nonzero일 필요는 없다. Mask가 유효하고 비퇴화한 작은 batch를 사용한다.

### A. Flow loss만의 gradient 검증

작은 v4 모델에서 force loss를 제외하고 flow loss만 backward한다.

- Decoder gradient가 finite이며 nonzero.
- 실제 decoder-consumed Z_t의 gradient가 finite이며 nonzero (`retain_grad` 또는 적절한 autograd 검사).
- Physics predictor의 해당 생성 경로 gradient가 finite이며 nonzero.
- Context encoder gradient가 finite이며 nonzero.
- Frozen ESM body의 gradient는 없음.
- Force mean head는 decoder가 mean을 소비하지 않으면 flow-only gradient가 없어도 정상임을 테스트에 반영. 분산 전용 head의 gradient는 항상 없어야 한다.

Decoder가 context만 사용해 테스트를 우연히 통과하지 않도록 Z_t와 physics predictor까지 직접 확인한다. Zero-init 등 실제 초기화 때문에 일시적으로 상류 gradient가 0이면 graph 단절과 구분해 보고하고, 실제 설정의 짧은 학습에서 경로가 활성화되는지도 확인한다. 단절을 숨기기 위한 loss 수정은 금지한다.

### B. Force loss만의 gradient 검증

- Force mean head, physics predictor의 mean 생성 경로, context encoder가 유효한 gradient를 받음. 분산 전용 head는 gradient가 없고 업데이트되지 않음.
- Decoder에는 force MSE만으로 gradient가 생기지 않음.
- Source force mapping과 normalizer가 기존 Stage 3 단위 계약과 일치. Padding mask, protein 평균, component 평균의 1/3을 작은 수작업 예제로 검증. 물리 mean/GT/scale을 동일 양의 상수로 스케일하면 normalized MSE가 보존되는지 확인.

### C. Joint optimizer 업데이트 검증

한두 번의 실제 optimizer step 전후를 비교한다.

- Context encoder, physics predictor의 사용 경로, force mean head, decoder의 trainable parameter가 유효하게 업데이트. 분산 전용 head/branch는 변하지 않고 optimizer에서 제외됨.
- ESM body는 변하지 않음.
- Optimizer parameter 누락·중복이 없음.
- 모든 loss 및 필요한 gradients가 finite.

### D. 초기화·resume·호환성 검증

- Checkpoint 없이 joint scratch 초기화 가능.
- 호환 v4 Stage 3 init 가능. 새 joint optimizer 상태로 시작하며 upstream trainable.
- Joint 저장→로드→resume에서 모델·normalizer·step·optimizer 등이 일치.
- v2/missing-architecture checkpoint를 v4로 가장한 입력은 명확히 거부.
- Frozen baseline은 기존 동작을 유지하고 upstream gradient가 없음.
- Source force 누락/atom mapping 오류는 명확히 실패.

### E. 작은 실제 데이터 smoke

가능하면 사용 가능한 GPU와 실제 유효한 trajectory pair의 작은 subset에서 10~30 optimizer step을 실행한다. GPU 사용 현황을 확인하고 기존 실행을 중단하거나 사용자 점유 GPU를 임의로 사용하지 않는다. CPU synthetic test와 실제 데이터 smoke를 구분해서 보고한다.

AMP나 DDP를 기본 지원하는 저장소라면 변경으로 unused parameters, 중복 backward, device mismatch가 생기지 않는지 실제 지원 범위에서 확인한다. DDP에 `find_unused_parameters=True`를 무조건 붙여 누락된 연결을 숨기지 않는다. Graph 상세 진단은 단일 프로세스에서 수행해도 된다.

Smoke에서는 두 loss의 절대 개선을 보장한다고 주장하지 마라. 연결성·finite 연산·실제 업데이트·save/resume 동작을 우선 확인한다. 가능하면 고정된 작은 batch에서 시작/종료 force RMSE와 flow error를 비교하되 작은 실험으로 일반화 성능을 주장하지 않는다.

환경 때문에 실행할 수 없는 검증은 이유와 정확한 미실행 항목을 기록하고, 실행 가능한 검증은 모두 완료한다. 장시간 본학습은 자동으로 시작하지 않는다.

## 10. 최종 산출물과 완료 기준

다음 내용을 작업 결과로 제공하라.

1. 변경 파일과 목적, 실제 training data/gradient 흐름 설명.
2. V4 joint scratch용 config와 실제 동작하는 실행 명령.
3. 호환 v4 Stage 3에서 joint init하는 명령, joint resume 명령. 없는 checkpoint 경로는 placeholder라고 표시.
4. 기존 frozen baseline을 실행하는 방법.
5. 모듈별 requires_grad, optimizer 포함 여부, 각 loss의 gradient 도달 여부를 정리한 표.
6. 실제 검증 명령·결과·미실행 항목과 작은 smoke 수치.
7. 현재의 v2 checkpoint가 왜 직접 사용 불가능한지와, 이제는 v4 Stage 3 사전학습 없이 joint scratch가 가능한지 명시.
8. 안정성 또는 메모리 제한, decoder가 실제 소비하는 Z_t 구성 요소, force mean head에 flow gradient가 도달하는지, 분산 head가 비활성/고정 모드인지에 대한 정확한 설명.

핵심 완료 조건은 **ESM 본체를 제외한 upstream과 decoder가 같은 학습 step에서 force MSE + flow loss로 학습되며, flow loss가 실제 Z_t 생성 경로까지 역전파되는 것**이다. `freeze_upstream: false`라는 설정만 변경한 상태로 완료 처리하지 마라.
