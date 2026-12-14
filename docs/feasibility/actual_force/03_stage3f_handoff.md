# Stage 3F 구현·검증 인계

이 문서는 첨부된 `hf_feasibility_03_stage_3f_prompt.md`의 요구사항을
구현물에 연결한 인계 문서다. 첨부 지침은 설계·검증 기준이고, 이 문서의
실행 명령은 사용자가 실제 Stage-4 transition 학습을 승인한 뒤 적용할
운영 템플릿이다.

## 구현 경계

- `feasibility/actual_force/stage3f.py`의 `Stage3FForceEncoder`는 현재
  `force_input [B,N,3]`만 받아 공통 `AtomPacking`으로 `[M,3]`으로 만든다.
  force는 `1x1o` polar vector와 `1x0e` magnitude로 입력되고, 기존의
  안전한 e3nn message block을 기본 2개 사용한다. 출력은 Stage 3G와 같은
  `64x0e + 8x1o + 4x1e`, pair `32x0e`다.
- `Stage3FFusion`은 atom을 equivariant projection + invariant scalar gate로,
  pair를 invariant projection + scalar gate로 더한다. gate 초기값은
  sigmoid 0.1이고, pair는 행 순서가 아니라
  `(batch, src_atom, dst_atom, edge_kind, bond_type)` stable ID로 정렬한다.
- `Stage3FModel`의 `geo` 또는 `force_enabled=False`는 geometry latent를
  그대로 반환한다. `zero`, `actual`, `shuffled`는 같은 파라미터/구조를
  사용하며 mode label을 입력하지 않는다. 예측 `mu/logvar`나 독립 force AE
  목적함수는 없다.
- `feasibility/actual_force/shuffle.py`는 donor manifest, split/domain/
  temperature/topology/gap 검사, N–CA–C frame의 명시적 degeneracy 오류,
  `R_current @ R_donor.T` 운반을 제공한다. donor가 없는 경우 fallback하지
  않고 실패/제외한다.
- `ActualForceBatch.with_force_input_tensor`는 raw target 검증 뒤 donor를
  별도 overlay로 붙인다. `force_current_raw`는 절대로 덮어쓰지 않는다.

## 검증 결과

다음은 짧은 smoke/test 범위이며, 장시간 학습은 수행하지 않았다.

```text
/home/ubuntu/miniforge3/envs/md/bin/python3.11 -m pytest -q \
  tests/feasibility/test_actual_force_stage3f.py \
  tests/feasibility/test_actual_force_stage012.py \
  tests/feasibility/test_actual_force_stage3g.py \
  tests/heavy_flow/test_stage3_physics.py
```

검증 항목은 geometry 고정·force 변경, finite non-zero gradient, rotation/
translation equivariance, atom packing, zero/bypass 구분, directed pair row
reorder, N–CA–C donor 운반 및 raw-force 보존이다. 전체 Stage 0–3G 회귀와
함께 실행했을 때 38개 테스트가 통과한다(환경에 따라 fixture 수가 다를 수
있다).

## 학습 실행 템플릿

첨부 지침상 Stage 3F는 Stage-4 transition loss에서 학습되므로, 현재
구현에는 장시간 학습 entrypoint를 임의로 만들지 않았다. 먼저 실제
Stage-4 runner 명령을 환경변수로 고정한 뒤 detached tmux로 실행한다.

```bash
cd /data1/miplab/wjyang/MDsurrogate
export STAGE3F_TRAIN_CMD='python -m <stage4_transition_entrypoint> \
  --config configs/feasibility/actual_force_stage3f.yaml \
  --stage3-checkpoint /path/to/frozen_stage3_checkpoint.pt \
  --split-manifest /path/to/split_manifest.json \
  --normalizer /path/to/train_normalizer.json'
./scripts/feasibility/train_stage3f_tmux.sh
tmux attach -t mdsurrogate-stage3f
```

동일한 명령을 nohup으로 실행하려면 `train_stage3f_nohup.sh`를 사용한다.
런처는 `contract-ready`를 자동으로 `training-ready`로 바꾸지 않으며,
실제 학습 runner가 checkpoint/split/test-exposure/normalizer hash를
`FeasibilityArtifacts.assert_training_ready()`로 확인해야 한다.

