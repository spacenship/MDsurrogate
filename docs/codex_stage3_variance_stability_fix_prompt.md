현재 repository의 HeavyFlow Stage 3에서 physics scalar latent의 과도한 크기와 분산 head의 clamp 포화를 수정해줘. 설명이나 수정 계획만 제시하지 말고, 실제 forward/loss/학습 코드를 확인한 뒤 필요한 변경과 짧은 검증까지 수행해줘. 먼저 AGENTS.md 등 repository 지침과 사용자 변경 사항을 확인하고 존중해줘. 파일명이나 클래스명은 추정해서 만들지 말고 실제 구현을 찾아 작업해줘.

목표는 Gaussian NLL을 유지하면서 upstream feature의 크기를 안정화하고, 분산 head에 유효한 gradient가 전달되도록 복구하는 것이다. 최종 설계의 sequence-conditioned geometry → residue context/refinement → atom/pair physics latent → force head 구조는 유지한다.

확인된 현상

현재 경로:
atom scalar latent → Linear 분산 head → raw log-variance → clamp(-10, 10) → loss에서 분산 정규화 → Gaussian NLL

실측값:
- Head 입력 RMS: 612,000 ~ 1,533,000
- Head 입력 절댓값 최대: 2,839,000 ~ 11,278,000
- Linear weight RMS / 절댓값 최대: 0.0680 / 0.1228
- Linear bias: -0.00958
- Raw log-variance: 117,000 ~ 4,856,000
- 검사한 원자 모두 upper clamp에 포화
- 분산 head weight / bias gradient norm: 모두 0
- Clamp 후 물리 단위 분산 약 22,026, 정규화 후 약 30.26
- 물리 단위 표준편차 약 148.41, 정규화 후 약 5.50

분산 약 22,026은 exp(10)과 일치한다. 현재 variance 출력은 상한에 의해 결정되고 있다. Head weight/bias의 크기보다 head 이전 latent의 크기를 먼저 조사해야 한다. 단, 최초로 feature가 커지는 모듈은 아직 확정되지 않았고, 분산 head의 gradient가 0이라는 사실이 평균 head나 encoder 전체의 학습 중단을 뜻하지는 않는다. 표에서 역산한 force scale을 코드에 하드코딩하지 말고 실제 저장된 normalizer를 사용해줘.

1. 실제 경로 확인 및 원인 추적

- Physics Predictor, geometry/refinement, force mean/variance head, force normalizer, Gaussian NLL, checkpoint 로딩, Stage 4 conditioning 소비 경로를 확인한다.
- 현재 mean/variance/log-variance의 단위, shape, mask, loss reduction을 먼저 정리한다. 기존 clamp의 정확한 위치와 detach/freeze/optimizer 등록 여부도 확인한다.
- 우선 C_atom → physics block 1~3 → Z_phys → variance head를 조사한다. 실제 block 수는 코드에 따른다.
- Padding을 제외한 유효 원자/edge에서 irreps별 RMS, 절댓값 최대, finite 여부를 기록한다. Scalar/vector/axial-vector를 분리한다.
- C_atom부터 크면 geometry encoder, residue pooling/context, atom refinement로 거슬러 올라간다. 특정 block에서 급증하면 normalization, tensor product, radial/gate network, message aggregation, residual addition 전후를 구분해서 기록한다.
- 가능하면 같은 작은 batch에서 현재 checkpoint와 같은 구성의 신규 초기화 모델을 각각 forward하여, 초기 구조에서 발생하는 증폭인지 학습 과정에서 커진 것인지 구분한다.
- 진단은 켜고 끌 수 있게 구현하고, 정상 학습에서 매 step 불필요한 hook/CPU 동기화/대량 로그가 발생하지 않도록 한다.

2. 확인된 upstream 증폭 원인 수정

- 측정으로 확인한 위치를 수정한다. 모든 layer에 무조건 normalization을 추가하거나 message sum을 일괄적으로 mean으로 바꾸지 않는다.
- Hidden message aggregation의 degree normalization, 중복 edge, 실제 이웃 수와 설정값의 불일치를 확인한다. 1/sqrt(z) 같은 보정은 기존 e3nn convention과 구현을 확인한 뒤 적용하며 이중 정규화를 피한다. 물리적인 pair-force 합산과 hidden message 합산은 구분한다.
- Tensor product 입력, radial weight/gate 출력, residual branch의 규모 및 기존 irrep/path normalization 설정과 실제 실행 여부를 확인한다.
- Residue attention pooling은 유효 원자에 대한 mask와 가중치 합이 올바른지 확인한다.
- 방향용 spherical harmonics가 상대 좌표를 사용하는지, normalize 옵션과 output normalization 설정을 혼동하지 않았는지 확인한다. 의도된 거리 의존성을 임의로 제거하지 않는다.
- Scalar 0e에는 일반 LayerNorm을 사용할 수 있다. Vector/axial-vector가 포함된 공유 feature에는 irreps 구조를 보존하는 normalization을 사용한다. 같은 irrep의 공간 성분에는 동일한 invariant scale을 적용하고 임의의 vector bias를 추가하지 않는다.
- 기존 zero-irrep sqrt backward NaN 수정은 보존한다. Norm의 안정화 항은 sqrt 안쪽에 두고, 필요한 norm/제곱/나눗셈은 autocast를 비활성화한 FP32 구간에서 계산한다. 이미 overflow한 값을 뒤늦게 float로 변환하는 방식으로 끝내지 않는다.
- 고정 상수로 전체 latent를 임의 축소하거나 clamp 범위만 늘려 현상을 숨기지 않는다.

3. 분산 branch 안정화 및 단위 계약 변경

- 공유 Z_phys를 유지한 채, 분산 branch에 들어가는 invariant scalar 0e 채널에 원자별 LayerNorm을 추가한다. 채널 축을 정규화하며 atom/batch 축과 혼동하지 않는다. 분산 하나를 출력한 뒤 LayerNorm하는 방식은 사용하지 않는다.
- 분산 head는 아래 경로로 변경한다:
  h_var = variance_norm(h_scalar_0e)
  raw = variance_head(h_var)
  var_norm = softplus(raw) + variance_floor
  logvar_norm = log(var_norm)
- raw는 이제 log-variance가 아니라 양의 분산으로 변환할 unconstrained parameter이다. 기존 raw log-variance의 clamp(-10, 10)는 이 경로에서 제거한다. Softplus만 기존의 큰 latent에 적용하는 것으로 끝내지 않는다.
- variance_floor는 정규화된 분산 단위의 config 값으로 둔다. 예시 시작값은 1e-6이며 기존 NLL의 eps와 일관되게 처리한다.
- 분산 branch 및 필요한 NLL 연산은 실제 FP32로 수행한다. 새 module은 __init__ 등 적절한 위치에서 등록하고 optimizer가 새 parameter를 포함하는지 확인한다.
- Gaussian NLL에는 동일한 기준의 force_norm, mean_norm, var_norm을 사용한다. Mean이 현재 물리 단위로 출력되면 기존 정상 변환을 유지하고, 이미 정규화되어 있으면 다시 나누지 않는다.
- 새 var_norm을 loss에서 다시 force_scale**2로 나누는 기존 처리는 제거한다. Log-variance 경로가 필요하면 logvar_norm을 직접 사용한다.
- 물리 단위 복원은 var_phys = force_scale**2 * var_norm, logvar_phys = logvar_norm + 2*log(force_scale)로 처리한다. Log-variance를 force_scale**2로 나누지 않는다.
- 기존 mean/target shape [B,N,3], 원자별 isotropic variance [B,N,1], atom mask, loss reduction 및 loss weight의 의미를 보존한다. 실제 shape가 다르면 구현에 맞춘다.
- 직접 NLL을 구현한다면 원자별 joint NLL은 상수항을 제외하고 0.5*(3*log(var_norm) + sum_xyz(error_norm**2)/var_norm)이다. 성분 평균 reduction과 원자별 합산 reduction의 3배 차이를 실수로 바꾸지 않는다.
- Stage 4, metric, 로그에서 기존 variance/log-variance를 소비하는 모든 위치를 확인한다. 필드 의미를 조용히 바꾸지 말고 normalized/physical 단위를 명시적으로 연결한다. 이번 작업에서는 Stage 4 decoder 구조나 sampler를 변경하지 않는다.

4. 초기화와 checkpoint 처리

- Parameterization이 바뀐 분산 head의 마지막 Linear는 작은 weight와 적절한 bias로 재초기화한다. 작은 nonzero weight를 기본으로 사용할 수 있다. Zero weight를 사용하면 첫 step에서 이 branch의 upstream gradient가 0이 되는 점을 검증 해석에 반영한다.
- 초기 정규화 분산 v0는 config로 지정하거나, upstream 수정 후 train calibration subset의 mean residual로 추정한다. 추정식은 valid atom에 대한 mean(sum_xyz((force_norm-mean_norm)**2))/3이다. Validation/test 통계는 사용하지 않는다.
- v0=1은 가능한 초기값 예시다. Softplus inverse(v0-variance_floor)를 bias로 사용하고, v0>variance_floor 및 역변환의 수치 안정성을 보장한다. v0=1이면 bias는 약 0.5413이다.
- 재초기화한 head의 optimizer state도 초기화한다. 전체 encoder/mean head/checkpoint를 자동으로 폐기하지 말고 finite 여부와 진단 결과에 따라 호환 가중치를 재사용한다.
- 기존 checkpoint는 새 variance 의미로 조용히 resume하지 않는다. Parameterization, variance 단위, normalization 설정을 checkpoint/config에 기록한다. 호환되지 않는 checkpoint에는 명확한 오류 또는 명시적 warm-start migration을 제공한다.
- 새 구성의 정상 checkpoint는 다시 로드할 때 head를 매번 재초기화하지 않는다.
- Stage 4에는 수정 후 실제로 학습·검증한 upstream을 전달해야 한다. 이번 짧은 검증 결과를 완료된 physics 사전학습으로 취급하지 않는다.

5. 필요한 검증만 수행

- 기존 실패 batch 또는 가까운 작은 실제 batch에서 수정 전후의 주요 지점 RMS/raw 출력/분산/gradient를 비교한다. 현재 코드가 제공된 실측과 다르면 차이를 보고하고 실제 경로를 기준으로 판단한다.
- Zero·near-zero·일반 irrep 입력에서 forward/backward가 finite인지 확인한다. 변경된 equivariant 경로는 작은 그래프에서 회전 시 force equivariance와 scalar variance invariance를 확인한다.
- 분산 head에 비최적·비상수 잔차를 주어 finite한 학습 신호가 전달되고, hard clamp 때문에 모든 gradient가 0이 되는 현상이 없어졌는지 확인한다. 최적점이나 특정 batch에서 gradient가 우연히 0인 것은 별도로 구분한다.
- 단위 변환, 이중 정규화 제거, 유효 atom mask, 기존 loss reduction 유지, 새 checkpoint save/load 및 legacy migration을 집중적으로 확인한다.
- 실행 가능한 작은 실제 batch로 약 20~50 optimizer step의 smoke run을 수행한다. NLL뿐 아니라 normalized force MSE, 예측 분산, latent 크기, gradient와 parameter의 finite 여부를 함께 기록한다. 모든 step의 단조 감소나 일반화 성능 향상을 성공 조건으로 주장하지 않는다.
- 기존 non-finite gradient 차단을 유지하고, 없으면 optimizer update 전에 검출하도록 추가한다. AMP 사용 시 unscale 이후 검사한다. NaN을 0으로 치환하여 학습을 이어가지 않는다.
- 실제 데이터/GPU가 없으면 가능한 작은 synthetic 검증까지 수행하고, 실제 batch 검증은 미수행으로 명시한다. 없는 결과나 실행하지 않은 테스트를 성공으로 보고하지 않는다.

작업 범위

- 기존 force normalizer 파일, ESM-C cache, 데이터 split, chunk rotation을 유지한다. Normalizer를 재추정하거나 전체 mdCATH를 새로 다운로드하지 않는다.
- 장시간 Stage 3 전체 학습이나 Stage 4 학습은 시작하지 않는다. 작은 진단과 smoke run까지만 수행한다.
- Sequence conditioning/fusion 구조 변경, 차원·layer 수 변경, 새로운 auxiliary loss 추가 등 이번 수치 문제와 무관한 개편은 하지 않는다.
- 사용자 변경 사항을 덮어쓰지 않고 필요한 수정만 한다. 원인이 확인된 routine 수정과 검증은 이어서 완료한다.

최종 보고에는 아래 내용을 포함해줘.

1) 최초로 큰 feature를 만드는 위치와 근거: 관찰된 사실과 아직 미확인인 원인을 구분
2) 실제 변경 파일 및 핵심 변경 내용
3) 수정 전후 수치 비교: latent RMS, head raw 값, 분산, gradient norm, NLL, force MSE
4) 실행한 검증과 결과, 실행하지 못한 검증 및 제한
5) 기존 checkpoint의 재사용/migration 방법과 새 출력의 단위 계약
6) 실제 repository에서 사용할 수 있는 진단·짧은 검증·학습 재개 명령어

설명만으로 마무리하지 말고, 접근 가능한 코드의 수정과 검증까지 수행해줘.
