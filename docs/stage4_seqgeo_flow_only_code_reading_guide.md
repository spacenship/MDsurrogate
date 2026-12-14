# Stage 4 SeqGeo Flow-only 코드 리딩 가이드

이 문서는 `stage4_seqgeo_flow_only` 실행 경로를 빠르게 파악하기 위한 코드 안내서다. 실행 스크립트에서 시작해 데이터 샘플, 모델 구성, rectified-flow 목표, optimizer update 순서로 따라가도록 구성했다. 링크의 줄 번호는 현재 체크아웃 기준이며 코드 수정 후에는 달라질 수 있다.

## 현재 실행 스냅샷

확인 기준은 다음 실행의 `launcher.log`와 `training.log`다.

- 실행 디렉터리: `outputs/heavy_flow/stage4_seqgeo_flow_only_batch4_micro2_gpu6_chunk0to5_jointv4_retry_20261021`
- 학습 스크립트: `experiments/heavy_flow/train_seqgeo_flow_only.py`
- 데이터: `data_rotation_stage4_seqgeo_flow_only_joint_v4_20261021/chunk_0000`부터 `chunk_0005`
- 실행 설정: batch 4, microbatch 2, chunk당 1,000 optimizer steps, 최대 350 residues/sample
- 장치: launcher에서 물리 GPU 6을 `CUDA_VISIBLE_DEVICES=6`으로 노출하고, trainer는 이를 `cuda:0`으로 사용
- 입력: heavy-atom 좌표와 topology. frame history 3개, 예측 lag 1 frame
- 목적함수: `rectified_flow_mse`; force label 미사용, force/physics 모듈 미생성, physics conditioning 비활성, `geometry_scale=0`
- 로그상 chunk 5가 global step 6,000에서 완료되고 `run_complete`가 기록됨

실제 실행 정보는 [launcher.log](../outputs/heavy_flow/stage4_seqgeo_flow_only_batch4_micro2_gpu6_chunk0to5_jointv4_retry_20261021/launcher.log)에서 확인한다. runner 파일의 상단 상수는 이전 실행용 기본값을 포함하므로, 현재 실행의 Python 경로·데이터 경로·출력 경로는 로그의 실제 subprocess command를 기준으로 읽는다.

## 전체 연결 관계

```mermaid
flowchart TD
    R["run_stage4_seqgeo_flow_only_corpus.py"] --> P["corpus_plan.py: pinned chunk/split"]
    R --> U["run_stage3_corpus.py utilities: download/slot/evict"]
    R --> A["audit_mdcath_coords.py: coordinate quarantine"]
    R --> E["precompute_esmc.py: ESM-C cache"]
    R --> T["train_seqgeo_flow_only.py: train each chunk"]

    T --> D["CoordinateOnlyTemporalPairDataset: history/current/future"]
    D --> C["HeavyFlowCondition: history, sequence, topology"]
    D --> Y["CoordinateFlowTargets: future coordinates"]

    T --> M["SeqGeoFlowOnlyModel"]
    M --> X["HeavyFlowContextEncoder"]
    X --> G["HeavyFlowAtomEncoder: ESM-C and atom geometry"]
    G --> F["atom-to-residue pooling and SequenceGeometryFusion"]
    F --> B["C-alpha backbone refiner and atom context"]
    M --> Q["FlowAtomTopology: fixed bonds and dynamic spatial graph"]
    T --> Z["build_flow_path: x0, x1, xs, target velocity"]
    C --> X
    C --> Q
    Y --> Z
    B --> V["FlowDecoder receives xs, time, context and predicts velocity"]
    Q --> V
    Z --> L["masked rectified-flow MSE"]
    V --> L
    L --> O["backprop, gradient clipping, AdamW step"]
    O --> K["checkpoint and metrics"]
```

핵심 경계는 `future` 좌표가 **학습 목표를 만들 때만** 쓰인다는 점이다. `FlowDecoder`의 입력에는 `x_future` 인자가 없고, seqgeo-only 모델은 physics state를 `None`으로 전달한다.

## 코드 읽기 순서

### 1. Chunk 실행과 데이터 준비

[run_stage4_seqgeo_flow_only_corpus.py](../scripts/run_stage4_seqgeo_flow_only_corpus.py)

- **17–45행**: 프로젝트 경로와 기본 실행값. 현재 실행의 값을 확인할 때는 아래 로그의 command와 대조한다.
- **61–78행**: manifest, chunk index, shard 크기로 입력 chunk 검증.
- **80–169행**: shard 다운로드, 좌표 audit/quarantine, ESM-C embedding 사전 계산. 이 seqgeo 경로는 force audit을 하지 않는다.
- **172–216행**: resume checkpoint와 corpus plan 검증. flow-only stage, force-free 표식, physics conditioning 비활성, force/physics 파라미터 부재를 확인한다.
- **219–268행**: trainer subprocess command 구성. GPU 번호, `cuda:0`, config, batch, residue limit, checkpoint resume가 한곳에 모여 있다.
- **271–332행**: 현재 chunk를 학습하는 동안 다음 chunk를 준비하고, checkpoint commit 뒤 이전 raw shard를 정리하는 rotation 흐름.
- **335–381행**: CLI 값 resolve, pinned corpus plan 로드, rotation lock.

runner는 [run_stage3_corpus.py](../scripts/run_stage3_corpus.py)의 `ShardDownloader`, `atomic_json`, `slot`, `evict`를 재사용한다. 이 유틸리티는 다운로드·파일 배치·정리에 해당하고 모델이나 loss를 만들지는 않는다.

chunk 구성의 출처는 [corpus_plan.py](../src/force_md/heavy_flow/corpus_plan.py)의 `build_plan`(27행 부근), `validate`(83행 부근), `chunk_entries`(102행 부근), `fixed_frame_split`(109행 부근)이다. plan digest로 실행 간 chunk membership과 temporal split을 고정한다.

좌표 품질 검사는 [audit_mdcath_coords.py](../scripts/audit_mdcath_coords.py)의 `audit_domain`(56행 부근)과 `main`(92행 부근)을 본다. 결과 quarantine은 coordinate-only dataset이 사용할 수 있는 frame을 제한한다.

### 2. 설정 파일 읽기

[stage4_seqgeo_flow_only.yaml](../configs/heavy_flow/stage4_seqgeo_flow_only.yaml)

- **3–17행**: optimizer/training 설정. ESM-C body frozen, sequence projection trainable, context LR `1e-5`, decoder LR `1e-4`, fp32, seed 17.
- **19–44행**: 6-block flow decoder, cutoff 6 Å, 최대 spatial neighbor 32, 매 forward spatial graph 갱신, physics conditioning false, `sigma_scale=0.1`, geometry scale 0.
- **46–59행**: heavy-atom 범위, future lag 1, temporal block 16, split seed.
- **61–64행**: 설정 파일의 기본 output 경로. 실행 시 `--output-dir` 인자가 이를 덮어쓸 수 있다.

[stage3.yaml](../configs/heavy_flow/stage3.yaml)은 이 실행에서 **모델 checkpoint를 불러오는 파일이 아니라 encoder 설정 템플릿**이다. trainer의 `_context_architecture`([train_seqgeo_flow_only.py 154–163행](../experiments/heavy_flow/train_seqgeo_flow_only.py#L154))은 `sequence_encoder`, `geometry`, `graph`, `context`, `history`만 복사한다. 템플릿 뒤쪽의 `physics`와 `force_head` 설정은 이 경로에서 모델로 만들어지지 않는다.

### 3. Trainer가 모델과 optimizer를 만드는 위치

[train_seqgeo_flow_only.py](../experiments/heavy_flow/train_seqgeo_flow_only.py)

- **1–7행**: 파일 docstring에 force-free 설계 의도가 명시돼 있다.
- **89–146행**: config schema와 값 검증. stage 이름, fp32, physics conditioning false, heavy atom 범위 등을 검사한다.
- **154–230행**: `_context_architecture`와 `build_model`. stage3 템플릿에서 seqgeo 설정만 취하고, context encoder와 flow decoder를 만든다. ESM-C 본체 freeze, projection trainable, 금지된 force/physics 파라미터가 없는지도 확인한다.
- **933–948행**: AdamW의 두 parameter group. context encoder와 decoder를 별도 learning rate로 업데이트하고, optimizer에 trainable parameter가 빠짐없이 포함됐는지 확인한다.
- **950–990행**: reader와 coordinate pair 생성, max residue 필터, strict checkpoint resume.
- **1017행 이후**: 학습 진행·checkpoint·metrics 기록 흐름을 읽는다.

### 4. 한 학습 sample이 만들어지는 과정

[train_seqgeo_flow_only.py](../experiments/heavy_flow/train_seqgeo_flow_only.py)

- **233–356행**: `CoordinateFlowTargets`와 `CoordinateFlowSample`, batch padding/collation. target 계약은 미래 좌표와 mask뿐이다.
- **359–400행**: `CoordinateOnlyTemporalPairDataset` 초기화. future가 없거나 history/current/future 중 quarantine된 frame이 있는 pair를 제외한다.
- **402–453행**: `_condition_for_frame`. sequence token, atom/residue mapping, atom type/name, chain flags, history 좌표를 `HeavyFlowCondition`으로 묶는다. force tensor는 없다.
- **455–497행**: `__getitem__`. history와 future를 `load_coordinate_array`로 읽고 topology/bond 정보를 붙인다. force 배열을 읽지 않는다.
- **505–583행**: pinned corpus chunk의 domain 집합 확인, `fixed_frame_split` 적용, history·current·future가 temporal block 경계를 넘는 pair 제외. summary에 `source_force_labels_used: false`를 기록한다.
- **586–613행**: `max_sample_residues`를 초과하는 domain의 pair를 학습 목록에서 제외한다. 현재 run은 350으로 제한한다.
- **862–879행**: `MdCathDataset` reader 설정. `load_plm=False`이고 coordinate quarantine을 전달한다.

history 길이와 frame 선택 규칙은 [history.py](../src/force_md/heavy_flow/history.py)의 `HistoryConfig.frames`를 함께 읽으면 된다. 현재 템플릿은 현재 frame을 포함한 3-frame history이며 lag 1로 다음 frame을 target으로 삼는다.

### 5. SeqGeo context가 만들어지는 과정

[seqgeo_flow_only.py](../src/force_md/heavy_flow/seqgeo_flow_only.py)

- **21–31행**: decoder에 넘길 `SeqGeoFlowContext`의 구성. atom/residue context, topology, temperature, lag, current position이 있고 force field는 없다.
- **33–58행**: model 등록부. decoder의 physics conditioning이 켜져 있으면 즉시 실패한다.
- **64–86행**: `encode_condition`. context encoder 결과와 graph로부터 `FlowAtomTopology`를 만든다.
- **88–106행**: `velocity`. decoder에 `physics_state=None`을 전달한다.
- **117–157행**: inference용 `sample` 경로. 학습의 update loop와 혼동하지 않도록 구분한다.

[context_encoder.py](../src/force_md/heavy_flow/context_encoder.py)

- **78–155행**: geometry encoder, atom-to-residue pooling, sequence/geometry fusion, Cα backbone refiner 구성. 기본 `ca_backbone` 모드에서는 별도 atom refiner를 추가하지 않는다.
- **206–265행**: forward 흐름. atom geometry/ESM 특징 생성 → atom invariant 및 identity 특징으로 residue pooling → Cα 위치로 residue center 고정 → residue fusion → backbone refinement 후 atom context 반환.

[geometry_encoder.py](../src/force_md/heavy_flow/geometry_encoder.py)

- **31–55행**: equivariant geometry encoder 설정.
- **268행 이후**, 특히 forward 구간 **약 330–424행**: ESM-C sequence embedding과 atom identity/history/graph feature를 합쳐 equivariant atom features를 계산하는 중심부.
- `_tensor_product_aggregate`는 edge 단위 equivariant message를 합산한다(77–116행).

[esmc_encoder.py](../src/force_md/heavy_flow/esmc_encoder.py)

- **325행 이후**: ESMC encoder 구성.
- **351행**: `train()`에서도 pretrained backend를 eval 상태로 유지.
- **414–464행**: cache/frozen backend 결과와 trainable projection을 구분해서 읽는다. chunk 준비 단계는 `precompute_esmc.py`(105행 이후 main)를 CPU로 실행해 cache miss 계산을 미리 수행한다.

[seq_geo_fusion.py](../src/force_md/heavy_flow/seq_geo_fusion.py)

- **31행 이후**: equivariant atom feature에서 invariant scalar summary를 만든다.
- **88–120행**: pair-biased residue self-attention과 fusion block.
- `ResidueGlobalContext` docstring(123행 부근)은 이 블록이 두 번째 ESM 입력을 받지 않는다는 점을 설명한다. ESM 표현은 앞단 atom geometry encoder를 통해 fusion 입력에 이미 반영돼 있다.

[ca_backbone.py](../src/force_md/heavy_flow/ca_backbone.py)

- **52행**: history에서 Cα 원자와 좌표를 추출.
- **107행 부근**: Cα residue graph 구성.
- **238행 이후**: `CAlphaBackboneRefiner`. residue context와 Cα trace를 갱신한 뒤 atom별 context로 전달한다.

### 6. Flow graph와 decoder

[flow_types.py](../src/force_md/heavy_flow/flow_types.py)

- **62–136행**: `FlowAtomTopology`. encoder graph에서 covalent/chain fixed edge를 보존하고, atom mapping과 spatial neighbor 설정을 들고 간다.
- **244–296행**: `_spatial_edges`. 전달받은 flow 좌표에서 spatial neighbors를 tensor 연산으로 선택한다.
- **299–375행**: `build_flow_graph`. fixed edges와 현재 위치 기반 spatial edges를 결합하고 정렬한다. GraphStats용 카운터는 한 번에 CPU로 옮긴다.

[flow_decoder.py](../src/force_md/heavy_flow/flow_decoder.py)

- **35–69행**: decoder 설정 검증.
- **213–305행**: decoder 구성. `use_physics_conditioning=false`이면 physics tensor product, force adapter/gate 모듈을 생성하지 않는다.
- **307–322행**: spatial graph 갱신/캐시 처리. 현재 설정 `spatial_recompute_every=1`이고 trainer가 `recompute_spatial=True`로 부르므로 매 update forward에서 현재 `x_s`로 이웃을 재구성한다.
- **388–430행**: forward 계약과 physics 분기. `x_s`와 시간, seqgeo context가 입력이고 미래 좌표는 입력되지 않는다. physics conditioning이 꺼진 상태에서 physics state가 들어오면 오류를 낸다.
- **431–477행**: atom/residue context, 위치, identity, time을 message-passing block에 주입해 dense `[B,N,3]` velocity를 반환한다.

geometry encoder의 초기 graph와 flow decoder의 동적 graph는 별도 경로다. encoder graph 생성은 [atom_graph.py 122행 이후](../src/force_md/heavy_flow/atom_graph.py#L122), decoder가 `x_s`에 따라 graph를 만드는 부분은 `flow_types.py`의 `_spatial_edges`와 `build_flow_graph`를 보면 된다.

### 7. Rectified-flow 목표와 optimizer update

[rectified_flow.py](../src/force_md/heavy_flow/rectified_flow.py)

- **138–189행**: `build_flow_path`. future를 current frame 기준으로 정렬해 `x1`을 만들고, current 주변 noise에서 `x0`를 구성한 뒤 random flow time `s`에서 `x_s=(1-s)x0+s x1`과 target velocity `x1-x0`를 만든다.
- **201–216행**: padding mask를 적용해 sample별 atom 평균을 낸 뒤 batch sample 간 평균을 계산하는 RF MSE.

[train_seqgeo_flow_only.py 615–704행](../experiments/heavy_flow/train_seqgeo_flow_only.py#L615)

한 optimizer step의 순서는 다음과 같다.

1. batch 크기만큼 pair index를 선택한다.
2. microbatch 단위로 좌표를 GPU에 옮긴다.
3. `build_flow_path`로 noisy interpolation과 velocity target을 만든다.
4. seqgeo condition을 인코딩하고 `FlowDecoder`가 velocity를 예측한다.
5. `rectified_flow_loss`를 계산해 microbatch 크기 비율로 backward한다.
6. 모든 microbatch gradient를 모은 뒤 gradient clipping과 AdamW `step()`을 한 번 수행한다.

`geometry_scale > 0`일 때만 geometry regularization을 계산한다(667–677행). 현재 0이므로 YAML에 bond/angle/torsion/chirality/clash weight가 적혀 있어도 이 실행에서는 해당 항을 계산하지 않는다. 따라서 현재 optimizer 목표는 flow loss 하나다. 이 부분은 [geometry_losses.py 291행 이후, 370행 이후](../src/force_md/heavy_flow/geometry_losses.py#L291)를 보면 설정된 weight와 실제 호출 조건을 구분하기 쉽다.

batch 4 / microbatch 2는 한 optimizer update에서 microbatch 두 묶음의 gradient를 누적한 뒤 `optimizer.step()`을 한 번 한다는 뜻이다. 각 chunk 1,000 step, chunk 0–5의 로그 global step 6,000이다.

## 파일 역할 빠른 표

| 구간 | 파일 | 맡은 역할 |
|---|---|---|
| orchestration | `scripts/run_stage4_seqgeo_flow_only_corpus.py` | chunk 준비·검증·사전 계산, trainer 실행, resume와 rotation |
| chunk/split | `src/force_md/heavy_flow/corpus_plan.py` | 고정 corpus plan, chunk membership, frame split |
| download utilities | `scripts/run_stage3_corpus.py` | downloader 및 shard slot/evict 같은 공용 유틸리티 |
| quality/cache | `scripts/audit_mdcath_coords.py`, `scripts/precompute_esmc.py` | 좌표 quarantine, ESM-C embedding cache 준비 |
| 실행 설정 | `configs/heavy_flow/stage4_seqgeo_flow_only.yaml` | decoder·optimizer·데이터 조건 |
| encoder template | `configs/heavy_flow/stage3.yaml` | seqgeo encoder architecture template 일부 |
| trainer | `experiments/heavy_flow/train_seqgeo_flow_only.py` | coordinate dataset, model 구성, loss/update/checkpoint |
| sample contract | `src/force_md/heavy_flow/types.py` | `HeavyFlowCondition` tensor 계약 |
| seqgeo model | `src/force_md/heavy_flow/seqgeo_flow_only.py` | condition encoding과 physics-free decoder 연결, inference sampling |
| context model | `context_encoder.py`, `geometry_encoder.py`, `seq_geo_fusion.py`, `ca_backbone.py` | sequence/geometry/residue/atom 표현 구성 |
| graph | `atom_graph.py`, `flow_types.py` | encoder graph와 decoder 동적 graph |
| velocity model | `flow_decoder.py` | 좌표 flow velocity 예측 |
| objective | `rectified_flow.py`, `geometry_losses.py` | RF path·masked MSE·선택적 geometry regularization |
| inference integrator | `solver.py` | Euler/Heun 적분. trainer update 경로에는 사용되지 않음 |

## 혼동하기 쉬운 점

- `stage3.yaml`의 physics/force 설정이 존재해도 이 trainer는 그 섹션을 encoder architecture로 복사하지 않고 stage3 checkpoint도 불러오지 않는다. `train_seqgeo_flow_only.py`의 `_context_architecture`와 `build_model`을 기준으로 확인한다.
- 이름이 비슷한 `stage4_joint_seqgeo_only.yaml`은 별도의 joint force/flow 실행 설정이다. 여기서 설명한 실행 설정은 `stage4_seqgeo_flow_only.yaml`이며, 로그의 `stage4_seqgeo_flow_only` stage와 일치해야 한다.
- 미래 좌표는 target velocity 계산에 사용하지만 decoder 입력에는 전달하지 않는다. 누수 여부를 읽을 때 `build_flow_path`와 `FlowDecoder.forward`의 인자 목록을 함께 비교한다.
- geometry loss weight가 YAML에 있는 것만으로 학습에 포함되는 것은 아니다. trainer가 `geometry_scale > 0`일 때만 해당 loss를 호출한다.
- runner 상수에 남아 있는 예전 Python 경로와 output path는 기본값이다. 실제 실행 경로는 현재 run의 `launcher.log` command가 기준이다.

## 빠른 코드리딩 경로

처음 읽을 때는 다음 구간만 순서대로 보면 실행 구조를 잡을 수 있다.

1. runner **219–268행**: 어떤 trainer 인자와 GPU 환경으로 실행하는지
2. trainer **154–230행**: force-free model이 어떻게 만들어지는지
3. trainer **455–497행**, **615–704행**: 좌표 pair와 한 optimizer step
4. `seqgeo_flow_only.py` **64–106행**: context에서 decoder로 가는 연결
5. `rectified_flow.py` **138–216행**: 목표 velocity와 실제 loss
6. `flow_decoder.py` **388–477행**: decoder 입력이 무엇이고 어떤 출력을 내는지

그 다음 표현 학습의 세부를 이해하려면 `context_encoder.py` forward(206–265행), `geometry_encoder.py`의 `HeavyFlowAtomEncoder`, `seq_geo_fusion.py` fusion block을 차례로 읽는다.
