# Heavy Flow v2: geometry·residue pooling·atom refiner·physics 보고서

## 범위와 기준 버전

이 보고서는 Cα backbone 경로가 아니라, 이전 Stage 3 학습에 실제 사용된 **heavy-atom refiner 포함 구조**를 설명한다.

| 항목 | 기준 |
|---|---|
| Architecture version | `heavy_flow_v2_geometry_context_pair_messages` |
| 학습 checkpoint | `outputs/heavy_flow/stage3_v2_batch32/corpus/corpus_0005_latest.pt` |
| checkpoint 기록 step | 7,505 |
| 확인한 구현 기준 | 저장소 기준 커밋 `0893b48`의 Stage 1–3 코드 및 `configs/heavy_flow/stage3.yaml` |
| 좌표 단위 | Å; force 단위 `kcal/mol/angstrom` |

현재 working tree에는 후속 Cα 경로와 variance 변경이 섞여 있으므로, 이 문서의 세부 설명은 기준 커밋 당시의 forward를 따른다. 해당 버전에서는 Stage 2가 `AtomContextRefiner`를 항상 생성하고 호출했다. Cα residue graph/refiner는 이 학습 경로에 없었다. 실제 체크포인트의 architecture metadata와 저장된 추론 분석도 위 v2 버전 및 checkpoint를 가리킨다.

## 전체 연산 흐름

```mermaid
flowchart LR
    X[현재 및 과거 heavy-atom 좌표] --> G[Stage 1 atom geometry encoder]
    S[Residue sequence] --> E[Frozen ESM-C-300M]
    E --> P[학습 가능한 64차원 projection]
    P --> G
    T[온도 T] --> G
    G -->|H_local: M × 232 equivariant| POOL[Atom-to-residue attention pooling]
    POOL -->|pooled equivariant residue features| INV[136차원 invariant geometry]
    INV --> RC[384차원 residue global self-attention]
    RC -->|residue scalar context broadcast| AR[2-block heavy-atom refiner]
    G -->|원래 atom feature skip| AR
    AR -->|C_atom: M × 232| PH[3-block atom/pair physics predictor]
    PH -->|atom scalar/vector/axial + edge pair latent| FH[Force distribution head]
    FH --> Y[Atom별 force mean + isotropic log-variance]
    GT[GT atomic force] --> LOSS[Masked Gaussian NLL]
    Y --> LOSS
```

핵심 경로는 다음과 같다.

```text
sequence + current/history coordinates + temperature
  → Stage 1 H_local
  → atom→residue pooling → invariant residue context
  → residue context를 atom에 broadcast + H_local skip
  → AtomContextRefiner → C_atom
  → atom/pair physics messages → PhysicsState
  → force mean/log-variance → force NLL
```

GT force는 마지막 loss target에만 들어간다. Geometry, refiner, physics predictor, force head는 입력 좌표와 모델 내부 표현만 사용해 예측한다.

## 1. Stage 1: sequence-conditioned atom geometry

주요 구현은 [`geometry_encoder.py`](../src/force_md/heavy_flow/geometry_encoder.py)의 `HeavyFlowAtomEncoder`이고, packed atom과 graph edge는 [`atom_graph.py`](../src/force_md/heavy_flow/atom_graph.py)에서 관리한다.

### 1.1 입력 node 표현

이전 학습 설정은 ESM-C-300M 본체를 고정하고 residue별 ESM embedding에 학습 가능한 64차원 projection을 적용했다. Projection 결과는 Stage 1 atom 입력에 들어간다. ESM embedding은 Stage 2 residue self-attention에 직접 다시 입력되지 않는다.

각 atom의 invariant scalar 입력 폭은 133이다.

| 입력 | 차원 | 의미 |
|---|---:|---|
| Atom type embedding | 16 | 원소/원자번호 |
| Atom name embedding | 16 | 원자 이름 |
| Residue type embedding | 16 | residue 종류 |
| ESM projection | 64 | 해당 atom의 residue sequence embedding |
| Structure flags | 6 | backbone, sidechain, terminal, chain 앞/뒤 경계, atom mask |
| History scalars | 4 | 현재 대비 거리 요약 및 frame 간 이동거리 요약 |
| Temperature scalars | 3 | `T/400`, `sin(0.01T)`, `cos(0.01T)` |
| Incoming bond summary | 8 | 이웃 bond embedding의 평균 |
| **합계** | **133** | `0e` channels |

좌표 history는 현재 포함 길이 3, 저장 frame 간격 1로 구성됐다. atom별 과거 좌표의 현재 좌표 대비 평균 벡터와 인접 frame 이동 벡터 평균을 각각 `v / ||v|| · tanh(||v|| / 6 Å)`로 bounded한 두 개의 `1o` polar vector로 추가한다. 평균·최대·마지막 상대 거리 및 frame 이동거리 평균은 scalar 요약으로 들어간다. History 벡터는 Cartesian component를 일반 scalar로 취급하지 않는다.

초기 입력 irreps는 `133x0e + 2x1o`이며 e3nn linear로 hidden state를 만든다. 이전 설정의 hidden irreps는 다음과 같다.

```text
96x0e + 24x1o + 8x1e + 8x2e = 232 channels / atom
```

따라서 `H_local`의 폭 232는 일반적인 232개 scalar가 아니다. 여기에는 even scalar, polar vector, axial vector 및 rank-2 even tensor가 irrep 규칙에 따라 함께 들어 있다.

### 1.2 Atom graph와 equivariant message passing

Graph는 활성 heavy atom을 packed index로 배열한다. 이전 설정에서는 topology covalent bond를 양방향 edge로 넣고, 현재 좌표에서 6 Å 안의 최대 32개 spatial neighbor를 directed edge로 추가했다. 별도 chain-adjacent edge는 추가하지 않았다.

각 edge의 invariant 입력은 거리 radial basis 16개, edge-kind embedding 8개, bond-type embedding 8개, 양 끝 atom scalar 요약 16개씩으로 총 64차원이다. Edge 방향의 `l=0..2` spherical harmonics도 함께 계산한다. 공간 edge에는 부드러운 cutoff envelope를 적용하고 covalent edge는 cutoff 바깥에서도 유지한다.

기본 네 개의 geometry block은 다음 계산을 반복한다.

1. Edge scalar를 edge MLP에 넣어 edge별 e3nn tensor-product weight를 계산한다.
2. source node와 edge spherical harmonics의 tensor product로 equivariant message를 만든다.
3. destination atom별 message를 합하고 `sqrt(in-degree)`로 나눈다.
4. node residual, node linear 변환, 집계 message 변환을 더한다.
5. irrep 단위 안정화 activation을 적용한다.

기준 버전 activation에서는 `l=0` scalar에 SiLU를 적용하고, vector/tensor에는 irrep norm에 의존하는 bounded activation을 적용했다. 0인 non-scalar irrep의 norm 역전파가 NaN이 되는 문제를 피하도록 norm 제곱에 작은 epsilon을 넣고 fp32에서 계산했다. Edge tensor-product 계산은 2048 edge chunk 및 activation checkpointing 설정을 사용했다. 이 Stage 1 출력 `H_local`은 이후 pooling뿐 아니라 atom refiner의 skip 입력으로도 직접 보존된다.

## 2. Atom→residue attention pooling과 residue context

구현은 [`equivariant_pooling.py`](../src/force_md/heavy_flow/equivariant_pooling.py)와 [`seq_geo_fusion.py`](../src/force_md/heavy_flow/seq_geo_fusion.py)이며, 실제 호출은 [`context_encoder.py`](../src/force_md/heavy_flow/context_encoder.py)에서 조립된다.

### 2.1 회전 불변 attention 점수

Pooling score를 만들기 전에 `H_local`을 136차원 invariant geometry feature로 변환한다.

- `0e` scalar channel은 그대로 사용한다.
- odd scalar가 있으면 parity를 유지하도록 절댓값을 취한다.
- 각 non-scalar irrep multiplicity마다 component norm 하나를 계산한다.

이번 설정의 폭은 `96 + 24 + 8 + 8 = 136`이다. Atom identity는 atom type, atom name, residue type의 8차원 embedding 세 개와 구조 flag 여섯 개를 합쳐 30차원이다. `[invariant geometry 136, atom identity 30]`의 166차원을 `166 → 64 → 1` MLP에 넣어 atom별 pooling logit을 얻는다.

### 2.2 Residue 내부 masked pooling

`atom_to_residue`와 batch mapping으로 atom을 residue group에 대응시킨다. 각 활성 residue 안에서만 pooling logits에 softmax를 적용하고, 그 하나의 scalar weight로 atom의 **전체 232 equivariant channels**를 가중합한다.

```text
H_residue[r] = Σ_a softmax(logit[a] | a∈r) · H_local[a]
```

Scalar로 가중합하므로 pooled vector/tensor의 방향·parity 변환 규칙이 유지된다. Padding residue는 0으로 남고, 활성 atom이 padding 또는 존재하지 않는 residue로 mapping되면 오류를 낸다. Atom별 attention weight와 packed↔dense residue mapping도 pooling 결과에 보존된다.

Residue pair bias용 위치는 각 residue에 속한 현재 heavy atom 좌표의 단순 평균이다. 이는 Cα 좌표나 학습된 좌표가 아니다. 이 centroid 간 거리로 pairwise spatial feature를 만든다.

### 2.3 136차원 geometry에서 384차원 global context로

Residue global-context 블록은 ESM tensor가 아니라 pooled invariant geometry `[B,L,136]`만 받는다. Linear projection으로 residue token `[B,L,384]`를 만든 뒤 4개의 residual self-attention block을 통과시킨다. 각 블록은 8-head attention과 `384 → 1536 → 384` GELU MLP로 구성된다.

Attention logits에는 head별 pair bias를 더한다. Pair-bias 입력은 residue 간 정규화 sequence 거리, 같은 chain 여부, sequence adjacency, spatial contact, chain break indicator의 5개 값과 centroid 간 거리의 16개 radial basis로 총 21개 feature다. 이를 작은 MLP가 8개 attention head bias로 변환한다. Padding key는 attention에서 제외되고, 각 block 뒤 padding residue token은 다시 0이 된다. Training config의 geometry-modality dropout은 0.1이며, 적용 시 residue geometry token과 centroid 기반 pair geometry를 함께 drop한다.

따라서 residue 단계는 “sequence를 다시 융합”하는 cross-attention이 아니다. Sequence 정보는 Stage 1의 ESM-conditioned atom geometry를 통해 들어오며, 이 단계에서는 pooling된 invariant geometry가 residue 간 장거리 self-attention을 거친다.

## 3. 이전 학습의 residue→atom 경로: heavy-atom refiner

이전 학습은 [`atom_context.py`](../src/force_md/heavy_flow/atom_context.py)의 `AtomContextRefiner`를 실제 forward에서 항상 실행했다. 입력 atom 순서는 Stage 1 graph의 packed heavy-atom 순서와 같다. Cα residue refiner, Cα graph, residue-to-atom Cα broadcast 단계는 포함하지 않는다.

### 3.1 Atom별 초기 결합과 원래 geometry skip

각 atom에 해당 residue의 384차원 scalar context를 mapping으로 broadcast한다. Atom identity `[30]`도 함께 붙이고 e3nn linear를 적용한다. 동시에 원래 Stage 1 atom feature에 별도 e3nn linear skip을 적용해 더한다.

```text
node₀ = node_init([H_local, C_residue(atom의 residue), identity_atom])
        + local_skip(H_local)
```

이 연결은 residue global context가 atom representation을 업데이트하더라도 Stage 1에서 계산한 원래 atom geometry가 refiner 출력까지 직접 전달되게 한다. 여기서 `identity_atom`은 type/name/residue embedding 각 8차원과 backbone, sidechain, terminal, chain 경계, atom mask flag 여섯 개로 구성된 30차원이다.

### 3.2 Heavy-atom edge message blocks

Refiner는 Stage 1과 같은 heavy-atom graph의 covalent 및 spatial edge를 사용한다. 각 edge feature는 radial basis 16 + edge-kind embedding 8 + bond embedding 8로 총 32차원이고, 방향 정보는 상대 좌표의 `l=0..2` spherical harmonics다.

기준 config의 refiner는 두 개의 e3nn block으로 구성된다. 각 block의 edge MLP가 32차원 edge 입력으로 tensor-product weight를 만들고, source atom irrep와 edge spherical harmonics로 메시지를 계산한다. 메시지를 destination atom에 합산해 `sqrt(in-degree)`로 정규화하고, node residual와 node/message linear 변환을 더한 뒤 irrep-aware 안정화 activation을 적용한다. 이 refiner도 edge chunking과 activation checkpointing을 사용한다.

출력 `C_atom`은 `[M,232]` equivariant atom state이며, 같은 값을 padded `[B,N,232]` 형태로도 정렬한다. Stage 3 physics predictor의 node 입력은 이 `C_atom`이다. 즉 이전 모델 경로는 residue context를 단순히 최종 atom 출력에 붙이는 데 그치지 않고, atom graph 위 두 번의 equivariant message passing으로 residue 정보를 원자별 local geometry와 다시 상호작용시킨다.

## 4. Stage 3: atom/pair physics latent와 force distribution

주요 구현은 [`physics_predictor.py`](../src/force_md/heavy_flow/physics_predictor.py), latent 및 atom/edge mapping 계약은 [`physics_types.py`](../src/force_md/heavy_flow/physics_types.py), force head는 [`force_head.py`](../src/force_md/heavy_flow/force_head.py)다.

### 4.1 Pair latent는 force에 쓰이는 message representation

Physics predictor는 `C_atom`과 현재 atom graph만 입력받으며, GT force를 받지 않는다. Atom feature의 invariant 요약은 136차원이다. 각 directed edge의 pair projection 입력은 아래를 합친 305차원이다.

```text
source invariant 136 + destination invariant 136
+ radial basis 16 + edge-kind 8 + bond-type 8 + distance 1
= 305 → 64 → pair latent 32
```

이 32차원 pair latent는 출력 전용 보조 head가 아니다. 기본 edge geometry feature(거리 basis, kind/bond embedding, 양 endpoint invariant 일부로 총 64차원)에 concat되어 세 physics block 모두의 edge MLP 및 tensor-product message 계산에 들어간다.

```text
C_atom endpoints → pair_projection → edge message weights/messages
                 → physics node update → atom force distribution
```

따라서 force loss의 gradient는 atom 표현 외에 pair projection 파라미터와 pair가 사용되는 physics message 경로에도 전달된다. `PhysicsState.edge_scalar`와 함께 `edge_index`, `edge_kind`, `bond_type`, `edge_mask`를 보존해 edge latent가 어떤 atom 쌍에 대응하는지도 유지한다. Pair latent는 물리적 net force를 pairwise force로 유일하게 분해한 값이 아니라 학습되는 interaction representation이다.

### 4.2 Equivariant physics message와 출력 latent

Physics graph는 Stage 1/2의 atom graph와 동일한 edge index 및 atom packed 순서를 쓴다. Edge 방향은 현재 상대 좌표에서 계산한 `l=0..2` spherical harmonics다. 세 physics block 각각은 edge-conditioned e3nn tensor-product message, destination 합산, `sqrt(degree)` 정규화, residual node update를 수행한다.

최종 node state에서 아래 출력을 만든다.

| Latent | Shape | Irrep/의미 |
|---|---|---|
| `atom_scalar` | `[M,64]` | `64x0e`, invariant scalar |
| `atom_vector` | `[M,8,3]` | `8x1o`, polar vector channels |
| `atom_axial` | `[M,4,3]` | `4x1e`, axial vector channels |
| `edge_scalar` | `[E,32]` | 각 graph edge의 invariant pair latent |

Axial vector channel마다 회전 불변 norm을 계산해 scalar 경로에 더한다. `PhysicsState`는 이 값들과 함께 atom batch/local mapping, atom mask, edge endpoint/index와 edge mask를 보존한다. 따라서 dense force 출력으로 복원하거나 이후 소비자가 edge latent를 조회할 때 atom과 pair 대응을 잃지 않는다.

### 4.3 Force head와 이전 Stage 3 objective

Force mean은 `atom_vector`의 polar vector 8개 channel을 학습 가능한 channel weight로 선형 결합해 만든다. Cartesian bias나 invariant scalar에서 임의의 Cartesian force를 직접 만드는 경로는 없다. 등방성 log-variance는 64차원 scalar latent에 `Linear(64,1)`을 적용하고 `[-10,10]` 범위로 clamp한다. 이것은 현재 후속 코드의 `normalized_softplus` 분산 head가 아니라 이전 v2 학습 head다.

기준 Stage 3 config는 force mean과 isotropic variance를 masked heteroscedastic Gaussian NLL로 학습했다. 해당 v2 config에는 MSE warm-up이 없다. Normalizer가 적용될 때 mean과 GT를 같은 force RMS로 나누고 log-variance에도 단위 변환을 반영한다. 각 atom의 3D residual NLL을 계산한 뒤 유효 atom 평균, protein 평균 순으로 집계한다. GT force가 사용되는 위치는 이 supervision 경로뿐이다.

## 5. 이전 학습 경로와 현재 코드의 구분

이전 학습에서 실행된 Stage 2 경로는 다음이다.

```text
Stage 1 H_local
  → equivariant residue attention pooling
  → invariant geometry residue self-attention
  → residue scalar context broadcast
  → AtomContextRefiner 2 blocks over heavy-atom graph
  → C_atom
```

현재 working tree의 `ca_backbone` 기본 경로는 구조적으로 다른 후속 변경이다. 따라서 현재 YAML의 `refinement_mode`나 현재 `context_encoder.py`를 열어 이전 학습 checkpoint의 계산을 추정하면 안 된다. 역사적 구현을 다시 열람할 때는 저장소에서 다음처럼 기준 버전을 확인한다.

```bash
git -C MDsurrogate show 0893b48:configs/heavy_flow/stage3.yaml
git -C MDsurrogate show 0893b48:src/force_md/heavy_flow/context_encoder.py
git -C MDsurrogate show 0893b48:src/force_md/heavy_flow/atom_context.py
```

## 6. 구현 참조

아래는 파일 단위 참조다. 일부 파일은 현재 working tree에서 후속 변경을 포함하므로, 이전 학습 구조와 정확히 대조할 때는 위 기준 커밋을 함께 사용한다.

- Stage 1 atom geometry / history: [geometry_encoder.py](../src/force_md/heavy_flow/geometry_encoder.py), [atom_graph.py](../src/force_md/heavy_flow/atom_graph.py)
- Atom→residue equivariant pooling: [equivariant_pooling.py](../src/force_md/heavy_flow/equivariant_pooling.py)
- Invariant residue global context: [seq_geo_fusion.py](../src/force_md/heavy_flow/seq_geo_fusion.py)
- 이전 Stage 2 경로 조립: [context_encoder.py](../src/force_md/heavy_flow/context_encoder.py)
- Heavy-atom residue-context broadcast/refiner: [atom_context.py](../src/force_md/heavy_flow/atom_context.py)
- Stage 3 atom/pair predictor와 mapping: [physics_predictor.py](../src/force_md/heavy_flow/physics_predictor.py), [physics_types.py](../src/force_md/heavy_flow/physics_types.py)
- 이전 force head 및 NLL: [force_head.py](../src/force_md/heavy_flow/force_head.py), [force_losses.py](../src/force_md/heavy_flow/force_losses.py)
- 이전 실행 설정: [stage3.yaml](../configs/heavy_flow/stage3.yaml)
- 해당 checkpoint 평가 기록: [full inference analysis](../outputs/heavy_flow/stage3_v2_batch32/full_inference/analysis.md)
