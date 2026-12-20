# Automobile_2d 프로젝트 개발 수준 평가

> 작성일: 2026-05-10
> 평가 범위: Phase 0~7 (`PLAN.md` / `runs/01_…/REPORT.md` ~ `runs/08_…/`)
> 기준: 2D 자율주행 RL 연구 프로젝트 시각 + 2024~2026 자율주행/RL 동향과의 거리.

---

## 1. 한 줄 요약

> **"2022년 학계 자율주행 RL 프로젝트의 골격에, 2026년 수준의 엔지니어링 디시플린(테스트·설정 분리·페이즈 리포트·실제 도로 데이터 통합)을 입힌 단독 개발자급 작품"**.
> 알고리즘적으로는 DreamerV2 시대(2020~2021)에 해당하고, 환경/툴체인/실험 운영 측면에서는 NuPlan·highway-env 라이브러리 사용 프로젝트들 가운데 상위권에 위치한다.

---

## 2. 무엇을 만들었는지 (관측된 산출물)

### 2.1 시뮬레이터 스택 (`src/env/`)
| 구성요소 | 구현 | 역사적 위치 |
|---|---|---|
| Bicycle kinematic model + 조향 각가속도 | `vehicle.py` (단위 테스트 14개) | Polack et al., IV 2017 — 학계 표준, 2010년대 후반 정착 |
| IDM follower 동적 차량 + 시간 트리거 이벤트 (BrakeEvent / LaneChangeEvent) | `world.py` | Treiber 2000 — 고전 |
| 사인파 곡률 도로 + per-episode 무작위화 | `world.py::centerline_offset/_tangent_angle/_curvature` | 자체 설계, highway-env가 안 다루는 영역 |
| **ADAS 28-beam multi-station raycast** (front_long 8 + corner 6+6 + rear 8) | `sensors.py::default_adas_suite` | 2020년대 ADAS 센서 배치를 충실히 모사한 자체 설계 |
| 4-key Dict 관측 (`raycast` / `ego_state` / `goal_relative` / `lane_sense`) | `driving_env.py` | `lane_sense`(2026-05 추가)로 LIDAR/IMU/GPS+goal/카메라+HD-map 모달리티 1:1 매핑 — **이 분해는 보통 학계 2D 환경에는 없음** |
| 7개 시나리오 + 중앙 레지스트리 + 등록 검증 (`make_scenario`) | `src/env/scenarios/` | NuPlan / CommonRoad / highway-env의 시나리오 모드와 비슷한 인터페이스 |

### 2.2 학습 스택 (`src/agent/`, `src/training/`)
| 구성요소 | 구현 | 역사적 위치 |
|---|---|---|
| PPO baseline (SB3) on 7 시나리오 × 50k step × 곡률 도로 | `train_ppo.py` | Schulman 2017 — 강화학습 표준 |
| **RSSM World Model** (Encoder + GRU prior/posterior + 4 reconstruction head + reward + continue) | `world_model/rssm.py` | Hafner et al. PlaNet(2019) → DreamerV2(2021) 논문 그대로의 구현 |
| Free-nats KL clamp / class-balanced continue BCE | `world_model/losses.py` | PlaNet(2019) + 일반 imbalanced BCE 기법 |
| **Dreamer-style joint training**: frozen WM 위에서 reparam actor + λ-return critic | `train_dreamer.py`, `dreamer_imagine.py` | DreamerV1(2020) 알고리즘에 가까움 (V3의 categorical latent / symlog / two-hot reward는 미적용) |
| Imagination horizon 효과 ablation (H=15 vs H=50, scenario-conditional best-H 합성) | Phase 5.5–5.6 | **연구급 분석**. 단순 주행 H=15, 동적 시나리오 H=50이라는 결과는 논문 한 편 분량 |
| **SkillLibrary + RuleBasedSelector + LearnedSelector** (Discrete(7) PPO, 10-frame stack) | `src/agent/skills/` | Options framework(Sutton/Bacon 2017) + 메타 RL의 단순화 형태 |
| 실제 도로 데이터(MOCT 노드/링크) → A* → 32 segment 시나리오화 + 75% arrival | `scenarios/sejong.py`, `scripts/build_sejong_route.py`, `eval_sejong_route.py` | NuPlan(2021) / nuScenes-like가 하는 일을 한국 ITS 데이터로 자체 구축한 형태 |

### 2.3 엔지니어링 운영
- **테스트 222+ 개**, ruff/mypy clean — 단독 개발자 RL 프로젝트로는 매우 이례적
- **YAML 기반 reward/vehicle/human-control 완전 분리** (CLAUDE.md §5.5 준수)
- **페이즈별 REPORT.md 8건** (`runs/01_…` ~ `runs/08_…`) — 실험 결과의 frozen snapshot
- **TensorBoard + 평가 비디오 + per-episode parquet** 일관 운영
- 메모리 시스템에 phase별 finding 적재 (Phase 6.A/6.B/7 finding 메모) — 자체 retrospection 가능

---

## 3. 시간축으로 본 위치 (연도 매핑)

| 항목 | 사용 기법의 학계 출현 시점 | SOTA 시점(2024~2026) | 본 프로젝트 위치 |
|---|---|---|---|
| 차량 동역학 | 2017 (Polack) | Differentiable physics, real-tire model | **2017 표준** ✓ (의도적으로 단순화) |
| 트래픽 모델 | 2000 (IDM) | Multi-agent learning, social-force | **2000 고전** ✓ |
| RL 알고리즘 (모델프리) | 2017 (PPO) | DSAC, REDQ, OPPO, MEME | **2017 표준** ✓ |
| 월드 모델 | 2019 (PlaNet) → 2021 (DreamerV2) → 2023 (DreamerV3) → 2024 (TD-MPC2, IRIS) | DreamerV3 / TD-MPC2 / latent diffusion WM | **2021(DreamerV2)** — V3 개선분 미적용 |
| 정책 hierarchy | 2017 (Options-Critic) → 2019 (HIRO/HRL) | Skill discovery, LLM-as-controller | **2017–2020** (수동 정의 스킬 + selector) |
| 1인칭 인지 | LIDAR raycast: 2018 (CARLA) / camera CNN: 2016 (Pilot-Net) | BEV transformer, occupancy network, vision-language | **2D raycast** — 2D project로서 의도적 단순화 |
| 도로 네트워크 | 2017 (Lanelet2) → 2021 (NuPlan) | Argoverse 2, Waymo Open Motion | **NuPlan-like 2D 단순화** + 한국 ITS 표준 데이터 직접 통합 (희소) |
| 시뮬→실 전이 | 2019~ (CARLA Leaderboard) | E2E foundation drivers (Wayve LINGO-2, GAIA-2, Tesla FSD v12) | **본 프로젝트 범위 외** (의도) |

**종합 연도**: **알고리즘은 2020~2021 academic baseline**, **환경/엔지니어링은 2022~2026의 모던 프랙티스**.

---

## 4. 동시대 비슷한 프로젝트와의 비교

### 4.1 본 프로젝트보다 단순한 것 (대다수 highway-env 튜토리얼)
- 보통 PPO/DQN baseline 1~2개 시나리오에서 멈춤
- World model 없음, skill hierarchy 없음
- 실제 도로 데이터 없음
→ **본 프로젝트가 명백히 위**.

### 4.2 본 프로젝트와 비슷한 것 (학사 졸업·석사 논문급 RL 자율주행)
- Highway-env / SMARTS / CARLA 위에 Dreamer 또는 SAC + DRQ 적용
- 단일 시나리오 정량 분석
- 일부 hierarchy 또는 BC + RL 결합
→ **본 프로젝트는 시나리오 다양성·페이즈 운영·실제 데이터 통합 측면에서 우위**.
→ DreamerV3 미적용·픽셀 미사용·멀티에이전트 미학습 측면에서 동급/약간 후위.

### 4.3 본 프로젝트가 못 따라잡는 것 (산업·top-tier 학계, 2024~2026)
- **End-to-end foundation driver** (Wayve LINGO-2, GAIA-2, Tesla FSD v12+, Waymo EMMA): 비전+언어+행동 통합 모델, 5만~수십만 시간 driving log
- **Generative world models** (GAIA-1/2, DriveDreamer, Cosmos, MagicDrive): 픽셀 생성 + 행동 조건부 → 무한 시나리오 합성
- **Closed-loop simulator + 실차 검증** (NuPlan, Waymax, Argoverse 2): 멀티에이전트 학습 + 실제 인간 운전 거동 분포 매칭
- **Constrained / Safe RL** (CMDP, shielded RL, formal safety): 본 프로젝트의 reward에는 안전제약 경성화 없음 (충돌 페널티 외)
→ **2D 시뮬 + 단독 개발자 스코프상 의도적 trade-off** — 비교는 부적절하나, 향후 방향 참고용.

---

## 5. 강점 (또래 프로젝트 대비 두드러지는 것)

1. **4-key 관측 분해의 현실 정합성**: `raycast`(LIDAR/RADAR), `ego_state`(IMU), `goal_relative`(GPS+goal), `lane_sense`(전방 카메라+HD-map). 단일 박스 관측을 쓰는 대다수 RL 환경 대비 디버깅·해석성 큰 우위.
2. **시나리오별 best-H 발견 (Phase 5.6)**: 단순 주행 H=15 / 반응형 H=50이라는 ablation은 평가 가치가 있는 연구 결과.
3. **Phase 6.A 실패 분석** (Rule selector가 sudden_brake_ahead에서 -54%): 모델이 잘 됨/안 됨을 정량+정성으로 같이 다룸 — 학생 프로젝트는 보통 잘 된 결과만 적음.
4. **Phase 6.B의 self-honesty**: 3개 RL selector variant가 모두 mode-collapse했고, 단일 selector RL이 룰을 못 이긴다는 결론을 그대로 적었음 — 방어적 글쓰기가 아님.
5. **한국 MOCT ITS 노드/링크 표준 데이터 직접 통합**: 학계 2D 프로젝트에서 매우 드뭄. NuPlan을 끌어다 쓰는 것보다 데이터 파이프라인 학습 효과 큼.
6. **테스트·설정·리포트 디시플린**: 단독 개발자 RL 코드베이스에서 ruff/mypy clean + 222 테스트 + per-phase REPORT는 보기 드문 수준.

---

## 6. 약점 / SOTA와의 격차

### 6.1 알고리즘
- **DreamerV3 미적용**: categorical latent (32×32 one-hot stochastic), symlog reward transform, two-hot return, percentile-based normalization 등이 빠져 있음. WM 손실은 V2 표준 (Gaussian + MSE + free-nats).
- **Dreamer 정책 ≪ PPO** (평균 0.28×, best-H 합성 0.36×): 5k step Dreamer라는 작은 budget이 한 원인. 그러나 imagination drift / horizon trade-off / done 클래스 불균형 등 본질적 이슈도 함께 잡혀 있어 단순 step 늘리기로는 부족할 가능성.
- **MLP만 사용**: actor/critic, encoder, decoder 모두 small MLP. 2024~2026의 transformer/Mamba 정책은 미반영.

### 6.2 환경
- **곡률 ≠ 실제 도로 곡률 분포**: Phase 7 Sejong 통합 단계에서 사인파 근사로 sagitta fit. >5m sagitta 곡선은 추적 부정확.
- **IDM 트래픽이 "non-learning"**: 다른 차량은 학습 안 함 → multi-agent equilibrium / interaction 학습 부재.
- **속도 분포 mismatch** (Phase 7 finding): ITS 30~50kph vs 학습 정책 72~108kph → 정책이 법규 위반. 환경의 reward에 speed limit 페널티 미반영.
- **Pixel 관측 미사용**: 의도된 결정이지만, 향후 generative world model로 가려면 추가 작업 큼.

### 6.3 평가
- **SOTA 자율주행 평가 metric 부재**: route completion, infraction score, NuPlan-style closed-loop score(CLS), failure taxonomy 등 학계 표준 지표가 빠져 있음. 보상 절댓값 비교만으로 일반화 어려움.
- **단일 도시(세종) 단일 경로**: domain randomization이 곡률/장애물에 한정. 도시 간 전이·시간대(주야)·날씨 변동 미평가.
- **Behavioral cloning 데이터 미활용**: `play_human.py`로 BC trajectory 수집 인프라는 있으나 BC pretraining/IL+RL 결합은 미수행.

### 6.4 안전·검증
- 충돌 페널티 외에 **constrained MDP / safety filter / Lyapunov 기반 안전제약 부재**.
- 형식 검증, 조작 boundedness 증명, **scenario stress testing**(adversarial agents) 없음.

---

## 7. "이 프로젝트가 어느 단계까지 학습 시뮬을 다뤘나"의 객관 점수

| 영역 | 점수 (10점 만점) | 근거 |
|---|---:|---|
| 환경 충실도 (2D 한정) | 8 | Bicycle + IDM + 곡률 + ADAS raycast + 4-key obs |
| RL 베이스라인 (PPO) | 8 | 7 시나리오 × 50k step × 곡률 무작위 → 수렴 + 비교표 작성 |
| World model | 6 | RSSM 충실 구현, V3 개선분 미적용, recon MSE 잘 떨어짐 |
| Dreamer joint training | 5 | 학습은 되지만 PPO 대비 0.3× 수준 — 알고리즘 격차 인식한 상태 |
| Skill / hierarchy | 6 | Library + Rule selector + Learned selector(supervised + RL) — 결과는 한정적 (mode collapse 진단 완료) |
| 실제 도로 통합 | 7 | MOCT ITS 직접 파싱, A* 라우팅, 32 segment 시나리오화. 75% 도착 — 첫 통합치고 양호 |
| 엔지니어링 (test/config/docs) | 9 | 단독 RL 프로젝트 상위 5% |
| 비교·평가 metric | 5 | 보상 절댓값 위주, NuPlan-style CLS 부재 |
| 안전·검증 | 3 | 충돌 페널티 외 안전 모듈 없음 |
| **종합 (가중 평균)** | **6.5–7 / 10** | **"단단한 학사 졸업논문 ~ 석사 1년차" 수준의 RL 자율주행 연구 코드베이스** |

---

## 8. "지금 이 프로젝트는 몇 년도 무엇과 닮았는가"

- **알고리즘 코어**: ~2021 DreamerV2 reproduction (V3 개선분 부분 누락)
- **환경**: 2018~2020년의 highway-env / commonroad-rl 후속작 + 자체 ADAS sensor 설계 추가
- **운영 디시플린**: **2024~2026 표준** (테스트, ruff/mypy, YAML, per-phase report, memory log)
- **실제 도로 통합**: 2022~2024 NuPlan 시대의 **대중적 단순화 버전** (한국 ITS 데이터 직접 사용으로 차별화)

→ 학생/단독 연구자가 1년 전후로 만든 **"의도된 2D scope의 알찬 RL 프로젝트"**. 산업 SOTA(GAIA-2, FSD v12) 같은 foundation driver와는 **scope 자체가 다른 트랙**임을 명심.

---

## 9. 후속 우선순위 추천 (가장 ROI 높은 순)

1. **DreamerV3 minimal upgrade** (`world_model/rssm.py`):
   - categorical latent (32×32 one-hot) + KL balancing
   - symlog reward + two-hot return distribution head
   - 기대: Dreamer↔PPO 격차 0.3× → 0.6~0.8× 개선
2. **Speed-limit 페널티 + ITS 도시 보상**: Sejong 정책 법규 정합성 (Phase 7 finding 직접 대응)
3. **NuPlan-style closed-loop score**: route completion / infraction count / time-to-collision metric 추가 — 보상 절댓값 비교의 일반화 부재 보완
4. **BC pretraining + RL fine-tune**: `play_human.py`로 모은 trajectory를 actor 초기화로 사용. 학습 step 절약 + sample efficient
5. **Multi-agent IDM → Multi-agent learning** (장기): 가장 큰 격차이지만 가장 비싼 변경
6. **Constrained RL or safety shield**: 충돌은 페널티가 아닌 hard constraint로. 학습 안정성과 평가 신뢰도 동시 개선

---

## 10. 결론

이 프로젝트는 **"2D 시뮬레이션이라는 의도된 좁은 범위 안에서, 단독 개발자가 Phase 0→7까지 일관된 디시플린으로 만들어낸 알찬 RL 자율주행 연구 코드베이스"** 다.

- 알고리즘은 2020~2021 학계 표준에 가깝고,
- 환경·엔지니어링은 2024~2026 모던 프랙티스에 가깝고,
- SOTA(2024~2026 foundation driver)와는 의도적으로 **다른 트랙**에 있다.

**"개인 프로젝트로 자율주행 RL을 어느 정도까지 진지하게 갈 수 있는가"** 의 좋은 레퍼런스 사례로 평가할 수 있으며,
DreamerV3 업그레이드와 NuPlan-style 평가 metric 두 가지만 보강해도 **2023~2024 학계 워크숍 페이퍼 수준**까지 도달 가능한 토대로 보인다.
