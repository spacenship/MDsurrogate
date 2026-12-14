# Prompt 1 — HeavyFlow actual-force feasibility: Stage 0·1·2 통합

당신은 현재 저장소의 HeavyFlow를 수정하는 coding agent다. 설계 설명만 하지 말고 아래 범위의 코드 연결·테스트·handoff 문서를 작성하라. 다만 장시간 학습, 전체 데이터 다운로드, 기존 checkpoint 덮어쓰기는 실행하지 말라.

## 1. 목표와 작업 범위

검증할 가설은 실제 현재 원자 force를 입력해서 만든 latent가, 구조·서열·온도만 입력한 모델에 비해 ns-scale 미래 heavy-atom 구조 예측을 개선하는가이다.

- 최종 실험: `p(X_future | X_history, S, T, lag, F_current)`.
- 실제 `F_current`를 학습·검증·테스트 때 모두 입력하는 oracle feasibility다. 구조에서 예측한 force latent 실험으로 바꾸지 말라.
- 이번 작업은 **Stage 0: 데이터·실험 계약, Stage 1: sequence-conditioned atom geometry, Stage 2: geometry global context**뿐이다.
- HeavyFlow와 **500-domain chunk rotation 코드는 이미 구현되어 있다. 반드시 실제 코드를 찾아 재사용·연결**하라. 새로운 chunk manager, 다운로더, 데이터 파이프라인을 중복 구현하지 말라.
- Stage 3G, 3F, 4는 후속 작업이다. 이번에는 공통 계약과 upstream 출력까지만 완성한다.
- 기존 production 학습·추론 경로와 사용자 수정 사항을 보존하고, 독립 feasibility 설정/entrypoint를 추가한다.

현재 아키텍처 참고값:

1. Frozen ESM-C-300M → trainable sequence projection 64D.
2. history 3 frames(현재 포함), stride 1 → e3nn atom encoder 4 blocks.
3. local atom irreps `96x0e + 24x1o + 8x1e + 8x2e`, 총 232D.
4. atom→residue attention pooling → invariant residue geometry 136D.
5. residue self-attention 4 blocks·8 heads → residue context 384D.
6. residue→atom broadcast + e3nn refinement 2 blocks + local skip → `G_t` 232D.
7. 현재 graph는 covalent + spatial, cutoff 6 Å, spatial max neighbors 32로 제시되어 있다.

그림과 코드가 다르면 위 숫자에 맞추려고 강제로 재구현하지 말라. 실제 class/config/checkpoint를 우선 확인하고 차이를 보고하라. 특히 ESM embedding dim은 cached tensor와 로드 모델로 확인한다. 그림의 1280D를 ESM-C-300M의 확정값으로 쓰지 말라.

## 2. 먼저 수행할 read-only 점검

- `AGENTS.md`, git status, 기존 테스트와 실행 지침을 읽는다.
- `rg`로 HeavyFlow Stage 1–4, dataset/collate, atom mapping, checkpoint loader, force normalizer, chunk rotation, trainer/resume 구현을 찾는다.
- `실제 파일·symbol → 재사용 방식 → 필요한 최소 수정` 표를 작성한다. 확인하지 않은 함수나 경로가 존재한다고 가정하지 말라.
- 구현된 chunk rotation의 단위(고유 domain), chunk 교체 시점, DDP/worker 동작, cache 소유권, resume 지원을 확인한다.
- 기존 체크포인트의 모델 설정·학습 split·force supervision 여부를 확인한다. 후속 검증 domain이 사전학습에 들어갔는지 추적한다.
- 필수 모듈/권한/데이터가 없으면 해당 사실과 필요한 입력을 보고한다. 다른 방식으로 우회하거나 자동 다운로드하지 않는다.

## 3. Stage 0 — 데이터 계약

기존 tensor layout(packed 또는 padded)을 유지하는 typed batch/adapter를 추가한다. 아래 명칭은 논리적 계약이며 실제 명칭은 handoff에 매핑한다.

| 필드 | 의미 및 shape 예시 |
|---|---|
| `x_history` | `[B,H,N,3]`, 현재 포함 H=3; 마지막이 `x_current` |
| `x_future` | `[B,N,3]`, 오직 target/loss 전용 |
| `force_current_raw` | `[B,N,3]`, 실제 시점 t의 heavy-atom forces |
| `force_current` | 같은 force의 고정 normalizer 적용값 |
| `atom_mask`, `history_mask` | padding 및 실제/반복 history 구분 |
| `atom_type`, `atom_to_residue`, `residue_mask` | 원자·잔기 정합성 |
| `bond_index`, bond attributes | 실제 topology; padding/cross-protein edge 금지 |
| `sequence_embedding` | `[B,L,d_ESM]`; residue mapping 포함 |
| `temperature`, `lag_ns` | 실제 온도 및 물리적 예측 간격 |
| `sample_id` 및 provenance | domain, replica, temperature, frame t, target frame, history frames, split |
| `units`, `transform_meta` | 좌표/힘 단위, centering·rotation·좌표 scaling 정보 |

필수 규칙:

1. 동일 sample의 history/current/future/force는 같은 domain·temperature·replica의 올바른 frame 관계여야 한다. lag는 저장 frame spacing으로 변환·검증한다. 기본 1 ns, 후속 `[1,2,4,8]` ns를 설정으로 지원한다.
2. 원자 identity는 최소 `(chain, resid, insertion_code, residue_name, atom_name)`과 topology의 고유 인덱스로 검증한다. 좌표와 force에 같은 heavy-atom selection/order를 적용한다.
3. 원자별 force를 residue별로 합산하지 않는다. 이번 입력은 **heavy atom 각각에 기록된 force**이며, 수소까지 모두 latent에 넣는 all-atom 실험이라고 부르지 않는다. 수소 force를 임의 합산하지 않는다.
4. 조건 입력과 target을 분리한다. Stage 1–3 조건 builder가 `x_future`, future force, target-derived edge에 접근하지 못하게 한다. actual-force 모드라도 제공하는 힘은 t의 force뿐이다.
5. 전체 rigid augmentation에서는 좌표와 force를 같은 회전으로 변환하고, force에는 병진을 적용하지 않는다. 조건 좌표계/정렬은 미래 target을 보고 결정하지 않는다. 기존 Kabsch·centering이 이 계약을 지키는지 확인한다.
6. 시점별 독립 회전/정렬을 사용 중이면 force와 history의 좌표계 변환까지 일치하는지 확인한다. atom permutation·PBC wrapping으로 잘못된 변위가 생기지 않게 기존 unwrap/align 규약을 재사용한다.
7. history 부족 시 기존 repeat-earliest 정책을 유지하되 mask에 표시한다. 다른 split/replica에서 history를 채우지 않는다.
8. train/validation/test는 chunk 배정 전에 고정한다. 기존 homology split이 있으면 재사용한다. random frame split으로 domain-generalization을 주장하지 않는다.

### 3.1 기존 500-domain chunk rotation 연결

- `chunk_size_domains=500`을 기존 설정에 연결한다. 이는 batch size가 아니라 train pool에서 활성화하는 **고유 protein domain 500개**다. 같은 domain의 온도/replica를 domain 여러 개로 세지 말라.
- 마지막 chunk의 나머지 domain을 버리지 않는다. pool이 500보다 작으면 전체를 사용하고 이를 로그에 표시한다.
- 기존 rotation 주기를 명시적 설정으로 노출한다. 모델/optimizer/scheduler는 chunk 교체 시 초기화하지 않는다. full-pool cycle과 chunk-local epoch를 구분한다.
- 한 cycle에서 모든 eligible train domain이 방문되도록 기존 schedule을 재사용한다. padding/중복 sample이 있다면 기록한다.
- 활성 chunk만 materialize/open하도록 유지한다. worker의 stale dataset·열린 HDF5 handle을 정리하고 교체된 domain을 실제로 샘플링하는지 확인한다.
- DDP를 쓰는 경우 rank별 chunk 불일치·중복 학습·deadlock을 막는다. 기존 shared chunk + sample sharding 규약을 우선 재사용한다. global/local batch를 로그에 구분한다.
- prefetch와 활성 chunk를 구분해서 RAM/disk 사용량을 기록한다. 기존 cache eviction 코드만 사용하고 원본/사용자 파일을 삭제하지 않는다.
- validation/test manifest와 평가 pair는 train rotation과 무관하게 고정한다. validation도 메모리 제한으로 나눠 읽을 수 있지만 평가 집합은 바꾸지 않는다.
- checkpoint/resume에 cycle, chunk ID와 domain 목록/hash, 실제 소비한 sample 위치, optimizer/scheduler, RNG, sampler state를 저장한다. worker prefetch 위치가 아니라 trainer가 소비한 위치를 기준으로 복원한다.
- exact mid-chunk resume를 기존 구조상 보장할 수 없다면 이를 숨기지 말고 최소 chunk-boundary deterministic resume를 구현하고 명시한다.

### 3.2 Force normalizer

- 기존 normalizer를 우선 재사용하되 rotation-compatible인지 검증한다. x/y/z별 서로 다른 scaling이나 고정 Cartesian mean subtraction은 이번 경로에서 사용하지 않는다.
- 필요하면 양의 공통 scalar scale(또는 atom-type별 scalar scale)로 나눈다. 힘의 방향과 원자 대응을 보존한다. 0-norm division이 없어야 한다.
- fit은 train-only 고정 manifest로 한 번 streaming한다. 500-domain rotation을 사용해 통계를 누적하고 fit state를 checkpoint할 수 있어야 한다.
- 모든 train domain 또는 사전에 선언한 고정 train calibration subset을 사용할 수 있다. 첫 활성 chunk만 보고 전체 통계인 것처럼 저장하지 않는다.
- split hash, calibration manifest hash, units, atom selection, algorithm version을 저장하고 이후 reuse한다. chunk/프로세스 실행마다 refit하지 않는다.
- 전체 fit/download는 지금 실행하지 않는다. 기존 통계가 유효하면 쓰고, 아니면 bounded fixture 검증과 사용자용 fit/resume 명령만 제공한다. fixture 통계를 production 통계로 쓰지 않는다.

## 4. Stage 1·2 — 새 모델 대신 기존 backbone adapter

기존 ESM cache → projection → atom encoder → residue context → atom refinement 경로를 그대로 호출한다.

- Stage 1/2에는 actual force를 주입하지 않는다. raw/predicted force, force latent 모두 입력 금지다.
- Stage 2가 geometry-only라는 말은 raw ESM embedding을 별도로 재입력하지 않는다는 의미다. Stage 1의 sequence-conditioned feature를 받아 서열 정보가 간접적으로 남는 것은 정상이다.
- atom feature를 residue로 압축하더라도 원자별 local skip과 최종 `G_t`를 보존한다.
- ESM은 frozen/eval 상태를 확인한다. lazy module 생성 후에도 freeze가 유지되는지 테스트한다. ESM을 임의 교체하거나 embedding을 재다운로드하지 않는다.
- 후속 probe 기본 모드는 기존 checkpoint에서 projection + Stage 1/2를 로드하여 frozen/eval로 사용하는 것이다. 이번에는 upstream을 새로 학습하지 않는다.
- compatible checkpoint가 없으면 random upstream을 freeze한 뒤 의미 있는 feasibility라고 진행하지 말라. 연결 테스트는 가능하지만 학습 준비 상태는 blocked로 표시한다.
- force-supervised checkpoint를 쓰더라도 실제 F_t가 없는 경로임을 구분한다. 이는 `geometry-input / force-pretrained backbone`이지 `force-supervision-free` baseline이 아니다.
- 과거 zero-channel norm 문제를 고려해 zero input, empty neighbors, padding에서 forward/backward finite 여부를 확인한다. `sqrt(sum(x²))` 뒤 epsilon을 더하는 방식은 0의 미분 문제를 해결하지 못한다. 기존 안전한 norm 구현을 재사용한다.

출력 계약 `GeometryCondition`:

- `atom_state` = G_t; `[B,N,232]` 또는 packed equivalent, irreps metadata 포함.
- `residue_context`; `[B,L,384]` 또는 실제 구현값.
- 필요 시 `local_atom_features`; 원자 순서·마스크 일치.
- current geometry graph: edge endpoints, bond/radius 구분, attributes, coordinate gauge, units.
- masks, atom/residue IDs, temperature, lag, source sample IDs.
- future target과 force tensor는 이 객체에 포함하지 않는다. 후속 3F가 별도 ForceInput을 받는다.
- 차원은 실제 checkpoint/config를 검증해 산출한다. `.irreps.dim`과 마지막 tensor 차원을 assertion으로 확인한다.

## 5. 반드시 실행할 테스트

1. atom order를 바꾼 fixture에서 잘못된 coord/force pairing 탐지.
2. 다른 future target으로 바꿔도 Stage 1/2 condition이 불변.
3. actual force를 임의 변경해도 Stage 1/2 condition이 불변.
4. rotation·translation equivariance/invariance, force rotation, mask/padding 테스트.
5. 1003개 mock domain으로 500/500/3 방문 및 단위 확인. 실제 1003개를 다운로드하지 않는다.
6. 작은 chunk fixture로 두 번 이상 rotation, worker 교체, 중간 resume, optimizer 지속성 테스트.
7. normalizer train-only fit/reuse, validation 값 변경에 대한 불변성, 회전 가환성, all-zero 안전성.
8. 여러 atom/residue 길이의 forward, frozen flag, device/dtype, zero-vector backward smoke.
9. available CUDA가 있으면 bounded 1-batch smoke; 없으면 GPU 테스트 미실행이라고 명시한다. 환경이나 권한을 우회하지 않는다.

## 6. 산출물과 종료 기준

- 최소 변경 코드와 feasibility 전용 config/entrypoint. 기존 구조를 우선 사용하고 없을 때만 `feasibility/actual_force/` 하위에 새 harness를 둔다.
- `docs/feasibility/actual_force/01_stage012_handoff.md` 작성: 실제 파일·symbol, batch/GeometryCondition 계약, dims/irreps, chunk 연결점, checkpoint 및 split provenance, normalizer 상태, 테스트 결과, 후속 명령.
- 이번 작업에서 장시간 학습은 실행하지 않는다. mock rotation과 작은 real-data smoke까지로 제한한다.
- 완료 보고는 `변경점 / 재사용한 chunk 코드 / 테스트 pass·fail·not-run / checkpoint·데이터 blocker / Stage 3G 실행 가능 여부`로 마무리한다.
- 모든 테스트가 실제 수행된 것인지 구분하고 성공 결과를 만들어내지 말라. 다음 단계는 이 handoff를 읽고 진행할 수 있어야 한다.

참고: e3nn의 irreps는 타입과 parity를 포함하므로 단순 채널 수만 맞추지 않는다. [e3nn 공식 문서](https://docs.e3nn.org/en/stable/api/o3/o3_irreps.html)
