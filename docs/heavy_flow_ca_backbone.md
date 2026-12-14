# Cα residue backbone refinement

현재 기본 architecture는 `heavy_flow_v4_ca_backbone_normalized_softplus_variance`다.
이 구조는 Stage 1의 전체 heavy-atom geometry encoder와 residue attention pooling을
유지하고, 예전 Stage 2의 atom-level refinement 두 block 대신 Cα residue graph에서
equivariant refinement 두 block을 수행한다.

```text
Stage 1 heavy-atom geometry (G_geo)
  -> invariant attention pooling + 136 -> 384 residue global context
  -> Cα residue graph refinement (2 e3nn blocks)
  -> residue-to-atom broadcast + original 232-channel atom skip
  -> G_t -> Stage 3 atom/pair physics Z_t
```

각 활성 residue는 atom-name vocabulary의 `CA` id로 정확히 하나의 Cα를 찾아야 한다.
원소가 탄소인지로 추정하지 않는다. 따라서 terminal cap의 `CAY`/`CAT`은 Cα로
잘못 취급되지 않는다. 누락·중복 Cα가 있으면 학습 sample을 조용히 통과시키지 않고
명시적 오류를 낸다.

Residue graph는 현재 Cα 위치에서 cutoff 12 Å, residue당 최대 16개 directed spatial
neighbor를 고른다. Peptide adjacency는 연속한 활성 residue 사이에 양방향으로
추가하고 `chain_break`에서 연결하지 않는다. 각 edge의 radial feature에는 모든
history frame의 Cα 거리 basis가 들어가며 spherical harmonics는 현재 Cα displacement로
계산된다. 모든 edge 선택은 거리 기준이며 message update는 e3nn tensor product와
parity-preserving norm activation을 사용한다.

Refined residue irreps는 기존과 같은 `96x0e + 24x1o + 8x1e + 8x2e`다. Atom state를
만들 때 refined residue feature와 atom identity를 해당 원자에 broadcast하고, Stage 1
atom feature에 equivariant skip을 더한다. 이 단계에는 atom-to-atom message passing이
없다. 기존 `AtomContextRefiner` 구현과 `atom_refine_*` 설정은 보존되어 있으며,
`context.refinement_mode: ca_backbone_then_atom`으로 설정했을 때만 Cα refinement 뒤의
두 번째 atom-level pass를 추가한다. 기본값 `ca_backbone`은 Cα 경로만 학습한다.

Stage 2 pair-bias 거리도 residue atom centroid 대신 실제 current Cα 좌표를 쓴다.
CA coordinates는 이동에 불변인 거리 bias와 equivariant spherical harmonics에만
사용된다. `ca_atom_index`와 residue backbone feature/mask는 `AtomContextOutput`에
남아 검증 가능하다.

## Checkpoint와 재학습

이전 v2/v3 Stage 3 checkpoint는 strict resume 또는 Stage 4 upstream으로 사용할 수 없다.
명시적 `--warm-start`는 이름과 shape가 맞는 Stage 1 geometry, pooling, fusion, physics,
force-mean 가중치만 초기화에 활용할 수 있다. 이전 `context_encoder.refiner.*`와
새 `context_encoder.backbone_refiner.*`는 구조가 달라 서로 로드되지 않으며, 새 Cα
refinement와 atom broadcast 파라미터는 Stage 3 force supervision으로 학습해야 한다.
Warm-start는 optimizer state를 이어받지 않으며 새 체크포인트를 곧바로 Stage 4에서
동결해 쓰면 안 된다. 기존 ESM-C cache와 단위/정의가 호환되는 force normalizer는
재사용할 수 있다.

기본 `stage2.yaml`, `stage3.yaml`, `stage3_mse_warmup.yaml`, `stage4.yaml`은 모두
`refinement_mode: ca_backbone`을 저장한다. History 길이를 바꾸면 같은 config의
`history.length`와 `context.backbone_history_length`를 함께 맞춰야 한다.

Focused verification:

```bash
cd /data1/miplab/wjyang/MDsurrogate
PYTHONPATH=.:src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /home/ubuntu/miniforge3/envs/esm3/bin/python -m pytest \
  tests/heavy_flow/test_stage2_seq_geo.py \
  tests/heavy_flow/test_stage2_atom_equivariance.py \
  tests/heavy_flow/test_final_architecture.py \
  tests/heavy_flow/test_stage3_stage4_handoff.py -q
```

Passing these small CPU tests validates wiring and equivariance only; it does not
establish that the Cα architecture has converged or improved force accuracy. The
Stage 3 training checkpoint must be freshly force-trained before Stage 4 training.
