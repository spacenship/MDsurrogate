# 별도 force variance/calibration 실험

기존 Stage 3 head/loss/runner는 수정하지 않는다. 새 파일:

- `experiments/heavy_flow/calibrated_force.py`: 실험용 head, NLL, metrics, save/load.
- `experiments/heavy_flow/validate_calibrated_force.py`: 실제 mdCATH 소규모 학습/검증.
- `tests/heavy_flow/test_calibrated_force_experiment.py`: 초기화·gradient·단위·mask·calibration·checkpoint 회귀 테스트.

## Parameterization과 단위

체크포인트의 **train-only reference RMS s**를 재사용한다. 소규모 validation에서 scale을 재추정하지 않는다.

```
normalized_variance = softplus(raw) + 1e-4
physical_logvar = log(normalized_variance) + 2 log(s)
```

variance linear weight=0, bias=inverse_softplus(1-1e-4)이므로 초기 normalized variance=1, physical logvar=6.59018이다. Scalar input에는 affine 없는 LayerNorm을 적용한다. 평균 force의 기존 vector mixing weight와 upstream을 복사하므로 head 교체 직후 mean prediction은 같다.

상한 hard clamp가 없고, raw=67처럼 기존 상한을 크게 넘는 경우에도 분산 감소 gradient가 전달된다. Softplus는 큰 음수에서 gradient가 작아질 수 있으므로 모든 범위의 gradient 문제를 해결하는 보장은 아니다. 양수 floor는 0 분산을 방지한다.

**기존 `force_loss`/`compute_force_metrics`를 연결하면 hard clamp가 재도입된다.** 실험 runner는 별도 NLL/metrics를 사용한다. Public force mean/logvar는 기존과 동일한 물리 단위다. 기존 scalar normalization과 같은 좌표 변환을 사용하며 Gaussian 상수는 생략한다.

## 실행

프로젝트 root(`/data1/miplab/wjyang/MDsurrogate`)에서:

```bash
PYTHONPATH=.:src OMP_NUM_THREADS=2 \
/home/ubuntu/miniforge3/envs/esm3/bin/python \
experiments/heavy_flow/validate_calibrated_force.py \
  --scope head --steps 200 --lr 3e-3 \
  --train-frames 2 --val-frames 1 \
  --output outputs/heavy_flow/calibration_experiment/head_new
```

`head`는 upstream을 eval/frozen으로 고정하고 실제 입력의 physics latent를 한 번 계산해 재사용한다. 학습 파라미터는 mean vector mixing과 variance linear다. 이 실험은 분산 교정 여부를 빠르게 검사하며 upstream 재학습 성능을 주장하지 않는다.

전체 학습 가능 upstream까지 미세조정:

```bash
PYTHONPATH=.:src OMP_NUM_THREADS=2 \
/home/ubuntu/miniforge3/envs/esm3/bin/python \
experiments/heavy_flow/validate_calibrated_force.py \
  --scope full --steps 20 --lr 1e-4 --eval-every 20 \
  --train-frames 2 --val-frames 1 \
  --output outputs/heavy_flow/calibration_experiment/full_new
```

- 기본 checkpoint는 `outputs/heavy_flow/stage3_v2/corpus/corpus_0004_latest.pt`다. `--checkpoint`로 변경한다.
- 기본 CPU/2 threads. 사용할 GPU가 확보된 환경에서는 `--device cuda:0`을 명시한다.
- scope별 기본값: head 200 steps/lr 3e-3, full 20 steps/lr 1e-4.
- 새 AdamW, weight_decay=0, gradient norm clip=10. 기존 optimizer moments는 가져오지 않는다.
- 기본은 수정된 NLL만 사용한다. `--mse-warmup N`은 앞 N updates를 normalized MSE로 학습하는 별도 ablation이며 이후 NLL로 전환한다.
- 작은 train panel은 매 순회마다 shuffle한다. batch=1.
- 출력 폴더가 이미 있으면 거부하여 기존 결과를 보호한다.

## 데이터와 비교 방식

원래 checkpoint split에서 train 2프레임, source same-domain validation 1프레임, source unseen-domain validation 1프레임을 선택한다. 각 split 내 서로 다른 domain의 nonzero frame을 선택해 실제 3-frame history를 사용한다. 이 네 프레임에서 기존 head, 교정 head 초기 상태, 학습 후를 비교한다.

`same_domain_validation` 명칭은 **원래 corpus split 기준**이다. 기본 소규모 실행에서는 이 domain도 선택한 두 train domain과 다르다. 따라서 tiny train domain의 시간 외삽 성능을 별도로 검증한 것으로 해석하면 안 된다. Validation labels는 평가에만 사용하며 early stopping/model selection에도 사용하지 않는다. 선택된 실제 domain/temp/replica/frame은 manifest에 남긴다.

프레임별 유효 원자 평균 후 프레임을 동등 가중한다. Summary RMSE는 평균 frame MSE의 제곱근이다. RMSE/MAE 단위는 kcal/mol/angstrom.

- `z2_mean = mean((F-mu)^2 / variance)`: 목표 1. 훨씬 작으면 과대 분산, 크면 과소 분산의 신호.
- `coverage_68`, `coverage_95`: Cartesian 성분별 |z|<=1, |z|<=1.95996 비율. Gaussian nominal은 68.27%, 95%. 3차원 force vector 공동 신뢰영역 coverage가 아니다.
- NLL quadratic/logvar 항, sigma RMS, force RMSE/MAE, zero baseline MSE ratio, cosine도 기록한다.

작은 프레임 내 원자들은 독립 표본이 아니므로 coverage가 nominal에 가까워도 전체 corpus calibration이 증명된 것은 아니다. 조건별/원소별 calibration 검증은 더 큰 고정 panel이 필요하다. NLL 감소만으로 force 정확도 개선을 판단하지 않는다.

## 산출물과 재사용

출력 폴더의 `manifest.json`, `events.jsonl`, `results.json`에 데이터 선택·학습 설정·기존/초기/최종 수치·gradient가 저장된다. `experiment_model.pt`는 **전체 upstream 및 수정 head**를 보관하며 큰 frozen ESM-C 가중치만 생략한다. Config의 local ESM-C 모델과 embedding cache가 필요하다. 기존 mutable `latest.pt`가 없어도 실험 모델을 다시 로드할 수 있다.

```python
from experiments.heavy_flow.calibrated_force import load_experiment
model, checkpoint = load_experiment(
    'outputs/heavy_flow/calibration_experiment/head_200/experiment_model.pt',
    device='cpu',
)
prediction = model(sample.condition).force_distribution
```

기존 production resume/Stage 4 loader에는 바로 연결하지 않는다. 실험 checkpoint는 별도의 stage tag를 갖는다. 이 runner는 중간 resume를 구현하지 않으며 완료 시 checkpoint를 저장한다.

검증:

```bash
PYTHONPATH=.:src /home/ubuntu/miniforge3/envs/esm3/bin/python -m pytest \
  tests/heavy_flow/test_calibrated_force_experiment.py -q
```

실제 소규모 실행 수치와 비교 그림: [실험 결과](../outputs/heavy_flow/calibration_experiment/report.md).
