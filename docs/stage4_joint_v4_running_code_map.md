# Stage 4 joint v4 코드 연결도

현재 작업 디렉터리의 `stage4_joint_v4_batch4_micro2_gpu6_chunk2_then3_20261007` 로그와 supervisor 기록을 기준으로 정리했다. 기록된 설정은 chunk 2부터 학습, chunk당 1,000 update, batch 4 / microbatch 2, 다음 chunk 3까지 이어가는 구성이다. 로그상 마지막 기록은 step 660이다. 이 셸에서는 GPU와 실행 프로세스를 확인하지 못했으므로 아래는 **최근 로그에 남은 실행 경로**를 나타낸다.

## 실행 및 데이터·모델 흐름

```mermaid
flowchart TD
    A[run_stage4_joint_corpus.sh<br/>esm3 환경·GPU 지정] --> B[run_stage4_joint_corpus.py<br/>chunk 순환·checkpoint 이어받기]
    B -->|현재 chunk 준비| C[run_stage3_corpus.py<br/>shard 다운로드·준비]
    B -. 다음 chunk 사전 준비 .-> C
    B -->|chunk마다 실행| D[train_joint_force_flow.py]

    C --> E[mdCATH HDF5]
    E --> F[HeavyFlowTemporalPairDataset<br/>history/current/future 쌍]
    F --> G[collate_heavy_flow<br/>batch를 device로 이동]
    G --> H[condition: history·현재 좌표]
    G --> I[targets: 현재 force·미래 좌표]

    H --> J[HeavyFlowContextEncoder<br/>ESM-C + 원자 기하 + residue/atom context]
    J --> K[PhysicsPredictor<br/>physics latent]
    K --> L[ForceHead<br/>현재 force 예측]
    J --> M[FlowAtomTopology<br/>고정 결합·chain edge]
    J --> N[condition bundle<br/>atom/residue context + physics + force]
    K --> N
    L --> N

    H --> O[build_flow_path<br/>future 정렬·noise·flow time]
    I --> O
    O --> P[x_s와 target velocity]
    N --> Q[FlowDecoder<br/>Cartesian velocity 예측]
    M --> Q
    P --> Q
    Q --> R[rectified-flow MSE]
    L --> S[masked force MSE]
    Q --> T[예측 endpoint]
    O --> T
    T --> U[geometry regularization]

    R --> V[총 loss = 6×flow + 3×force + 1×geometry]
    S --> V
    U --> V
    V --> W[backprop·optimizer update]
    W --> X[checkpoint.pt · metrics.jsonl]
    X --> B
```

## 핵심 파일

| 파일 | 역할 |
|---|---|
| [`scripts/run_stage4_joint_corpus.sh`](../scripts/run_stage4_joint_corpus.sh) | esm3 Python 환경과 GPU 번호를 설정하고 corpus runner를 시작한다. |
| [`scripts/run_stage4_joint_corpus.py`](../scripts/run_stage4_joint_corpus.py) | chunk 준비, 다음 chunk 사전 다운로드, 학습 subprocess 실행, checkpoint 기반 chunk 이어받기를 관리한다. |
| [`scripts/run_stage3_corpus.py`](../scripts/run_stage3_corpus.py) | shard 다운로드·검증·준비 및 순환용 데이터 관리 코드를 제공한다. |
| [`experiments/heavy_flow/train_joint_force_flow.py`](../experiments/heavy_flow/train_joint_force_flow.py) | dataset/model 구성, microbatch별 forward, 세 loss 합산, optimizer update와 checkpoint 저장을 담당하는 학습 진입점이다. |
| [`configs/heavy_flow/stage4_joint.yaml`](../configs/heavy_flow/stage4_joint.yaml) | Stage 4 loss 가중치와 decoder 설정을 둔다. 현재 값은 flow 6, force 3, geometry scale 1이다. 실행 시 batch 4와 chunk당 1,000 step은 runner 인자로 지정된다. |
| [`configs/heavy_flow/stage3.yaml`](../configs/heavy_flow/stage3.yaml) | Stage 4가 재사용하는 context/geometry/physics upstream 구조와 history 설정을 정의한다. |
| [`src/force_md/heavy_flow/physics_dataset.py`](../src/force_md/heavy_flow/physics_dataset.py) · [`data.py`](../src/force_md/heavy_flow/data.py) | mdCATH frame을 current-force/future-coordinate 학습 쌍으로 만들고 batch tensor로 묶는다. |
| [`src/force_md/heavy_flow/context_encoder.py`](../src/force_md/heavy_flow/context_encoder.py), [`geometry_encoder.py`](../src/force_md/heavy_flow/geometry_encoder.py), [`physics_predictor.py`](../src/force_md/heavy_flow/physics_predictor.py), [`force_head.py`](../src/force_md/heavy_flow/force_head.py) | sequence와 기하 정보를 context로 인코딩하고 physics latent 및 현재 force를 예측한다. |
| [`src/force_md/heavy_flow/atom_graph.py`](../src/force_md/heavy_flow/atom_graph.py) · [`flow_types.py`](../src/force_md/heavy_flow/flow_types.py) | 원자 그래프와 고정 결합/chain topology를 관리한다. Flow topology는 현재 flow 좌표에서 spatial neighbor를 갱신한다. |
| [`src/force_md/heavy_flow/sampler.py`](../src/force_md/heavy_flow/sampler.py) | upstream, force head, decoder를 `HeavyAtomFlowModel`로 묶고 condition bundle과 velocity 호출을 제공한다. |
| [`src/force_md/heavy_flow/flow_decoder.py`](../src/force_md/heavy_flow/flow_decoder.py) | condition bundle과 현재 중간 좌표 `x_s`, flow time으로 원자별 Cartesian velocity를 예측한다. |
| [`src/force_md/heavy_flow/rectified_flow.py`](../src/force_md/heavy_flow/rectified_flow.py) | 학습용 future 정렬, noisy path/target velocity 생성과 rectified-flow MSE를 계산한다. |
| [`src/force_md/heavy_flow/force_losses.py`](../src/force_md/heavy_flow/force_losses.py) · [`geometry_losses.py`](../src/force_md/heavy_flow/geometry_losses.py) | 정규화된 현재 force MSE와 endpoint 기하 regularization을 계산한다. |
| [`src/force_md/heavy_flow/checkpoint.py`](../src/force_md/heavy_flow/checkpoint.py) | checkpoint와 normalizer의 구조·호환성을 검사한다. 저장/재개 흐름은 trainer와 corpus runner가 호출한다. |

학습에서 `rectified_flow.py`는 매 update마다 학습 경로와 loss를 만든다. 추론 때 반복 적분을 수행하는 `solver.py` 경로와는 구분된다.

관련 실행 기록: [`supervisor.log`](../outputs/heavy_flow/stage4_joint_v4_batch4_micro2_gpu6_chunk2_then3_20261007/supervisor.log), [`training.log`](../outputs/heavy_flow/stage4_joint_v4_batch4_micro2_gpu6_chunk2_then3_20261007/training.log).
