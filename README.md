# Autonomous Driving 2D — 강화학습 기반 자율주행 에이전트

> 2D 환경에서 자율주행 에이전트를 학습시키는 연구·엔지니어링 프로젝트.
> Plan은 고전 알고리즘(`A*`)에 외주를 주고, **AI는 "주어진 경로 위에서의 안전·효율적 주행"** 과
> **"단위 스킬(차선변경, 추월, 협로 등) 수행 + 경성 안전 필터(Safety Shield)"** 에 집중합니다.

![Sejong ITS A* Route](data/sejong_route.png)

---

## 프로젝트 목표

1. **2D 시뮬레이션 환경**에서 자율주행 에이전트를 학습시킨다 (3D 미사용).
2. 차량은 실제 운전과 동일한 연속 제어를 받는다:
   - 조향 각가속도: `[-1, +1]`
   - 엑셀: `[0, 1]`
   - 브레이크: `[0, 1]`
3. 차량은 **1인칭 시점(raycast 센서)** 으로 주변을 인지한다.
4. 학습된 에이전트는 **World Model을 내장**하여 자신의 위치와 미래 상황을 시뮬레이션할 수 있다.
5. 출발지 → 목적지 도달에 대해 보상을 극대화한다.

---

## 시스템 계층 구조

```
┌────────────────────────────────────────────────────┐
│  Mission Layer    : 사람이 (start, goal) 지정      │
├────────────────────────────────────────────────────┤
│  Plan Layer       : A* / RRT (외주, 학습 제외)     │
├────────────────────────────────────────────────────┤
│  Skill Layer      : 차선변경/주차/추월 (학습)      │
├────────────────────────────────────────────────────┤
│  Control Layer    : 핸들/엑셀/브레이크 (학습 메인) │
└────────────────────────────────────────────────────┘
```

자세한 내용은 [ARCHITECTURE.md](./ARCHITECTURE.md) 참조.

---

## 설치

### 환경 요구사항
- Python 3.10+
- Windows 10/11 (PowerShell) 또는 Linux/macOS
- GPU 권장 (CUDA 11.8+) — World Model 학습 시 필수

### 설치 절차

```powershell
# 가상환경 생성
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate    # Linux/macOS

# 의존성 설치
pip install -r requirements.txt

# (선택) 개발 의존성
pip install -r requirements-dev.txt
```

---

## 빠른 시작

### 1. 키보드로 직접 운전해보기 (BC 데이터 수집용)

```powershell
python scripts/play_human.py --scenario lane_follow
```

방향키 또는 WASD로 조작. 운전 데이터는 `data/trajectories/` 에 자동 저장됩니다.

### 2. PPO 베이스라인 학습 (Phase 1)

```powershell
python scripts/train.py --config configs/training/ppo_lane_follow.yaml
```

### 3. 학습된 에이전트 평가

```powershell
python scripts/evaluate.py --checkpoint runs/lane_follow_ppo/best.pt
```

---

## 프로젝트 구조

```
autonomous-driving-2d/
├── README.md            ← 본 파일
├── PLAN.md              ← 단계별 마일스톤
├── ARCHITECTURE.md      ← 시스템 구조 상세
├── CLAUDE.md            ← Claude Code 작업 컨텍스트
├── src/
│   ├── env/             ← 시뮬레이션 환경
│   ├── planner/         ← Plan Layer (외주 알고리즘)
│   ├── agent/           ← Skill + Control + World Model
│   ├── training/        ← 학습 루프
│   └── visualization/   ← 렌더링, 디버깅 시각화
├── configs/             ← YAML 설정 파일
├── data/                ← 사람 운전 데이터 (BC용)
├── notebooks/           ← 실험·분석
├── tests/               ← 단위/통합 테스트
└── scripts/             ← CLI 진입점
```

---

## 학습 단위 — 8가지 스킬

| 스킬 | 난도 | World Model 활용도 |
|------|------|-------------------|
| 차선 유지 (Lane Following) | ★ | 낮음 |
| 속도 제어 (Cruise Control) | ★ | 중간 |
| 차선 변경 (Lane Change) | ★★ | **높음** |
| 추월 (Overtaking) | ★★★ | **높음** |
| 합류 (Merging) | ★★★ | **높음** |
| 교차로 통과 (Intersection) | ★★★ | 중간 |
| 평행 주차 (Parallel Parking) | ★★★★ | **매우 높음** |
| 직각 주차 (Perpendicular Parking) | ★★★ | 높음 |

각 스킬은 독립적으로 학습 가능하며, 추후 메타 컨트롤러가 어떤 스킬을 언제 호출할지 결정합니다.

---

## 모델 / 알고리즘 / 레퍼런스

본 프로젝트가 사용한 핵심 모델·알고리즘과 출처입니다. 모든 구현은 `src/` 트리 안에 있고, 외부 라이브러리는 `requirements.txt`로 관리됩니다.

### 환경 (`src/env/`)
| 항목 | 사용처 | 출처 |
|---|---|---|
| Kinematic bicycle model (전륜 조향, 1차 적분) | `vehicle.py::kinematic_bicycle_step` | Polack et al., *The kinematic bicycle model: a consistent model for planning feasible trajectories for autonomous vehicles* (IV 2017) |
| **IDM** — Treiber Intelligent Driver Model | `world.py::idm_acceleration` | Treiber, Hennecke, Helbing, *Congested traffic states in empirical observations and microscopic simulations* (Phys Rev E, 2000) |
| Sinusoidal road curvature (per-episode 무작위) | `world.py::centerline_offset/_tangent_angle/_curvature` | 자체 설계 (Phase 3 iter 4) |
| ADAS-style multi-station raycast (28 빔: front_long 8 + 코너 6+6 + rear 8) | `sensors.py::default_adas_suite` | 일반 차량 센서 배치를 흉내낸 자체 설계 |

### 학습 (`src/training/`, `src/agent/`)
| 항목 | 사용처 | 출처 |
|---|---|---|
| **PPO** (clipped surrogate, GAE) | `train_ppo.py` (Stable-Baselines3 v2 wrapper) | Schulman et al., *Proximal Policy Optimization Algorithms* (2017) |
| **RSSM** (Recurrent State-Space Model) — 통합 World Model | `agent/world_model/rssm.py` | Hafner et al., *Mastering Atari with Discrete World Models* (Dreamer-V2, ICLR 2021) |
| Free-nats KL 클립 (KL collapse 방지) | `agent/world_model/losses.py::kl_loss` | Hafner et al., *Learning Latent Dynamics for Planning from Pixels* (PlaNet, ICML 2019) |
| Class-balanced BCE (continue head) | `agent/world_model/losses.py::continue_loss` | imbalanced classification 일반 기법 (rare-class loss reweighting) |
| **λ-return** (TD-λ, n-step bootstrap의 일반화) | `agent/policy/returns.py` | Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.) §12.10 |
| Dreamer-style imagination joint training (frozen WM + actor/critic via λ-return) | `training/train_dreamer.py` | Dreamer-V2 (위와 동일) |
| Reparameterized stochastic actor + tanh squash + 박스 매핑 | `agent/policy/actor_critic.py` | SAC 계열 standard practice (Haarnoja 2018) |

### 데이터
| 항목 | 사용처 | 출처 |
|---|---|---|
| **MOCT 표준 노드/링크 데이터셋** (한국 도로 geometry: shp + dbf, EPSG:5179 한국 TM) | `data/NODELINKDATA_*/` (Phase 7+ 실제 도로 진입 시 사용 예정) | 국토교통부 ITS 표준 데이터 — [its.go.kr](https://its.go.kr/nodelink/nodelinkRef) |

### 우리가 자체 정한 것 (논문 인용 없음)
- 시나리오별 reward weight YAML (`configs/rewards/<scenario>.yaml`) — CLAUDE.md §5.5 따름
- 곡률 무작위화 범위 (amplitude 0.5–3.0 m, wavelength 80–200 m)
- continue head class balance weight = 100 (rare done step ≈ 0.6%에 맞춤)
- imagination horizon: 단순 주행은 H=15, 동적 반응형은 H=50 (시나리오 의존)

---

## 현재 결과 요약

(2026-05 기준; 7개 시나리오 × 5 episode 평가 평균. 곡률 무작위 도로.)

### Phase 3 iter 3 — PPO 베이스라인 (50k step, 곡률 도로)
| 시나리오 | mean reward | std |
|---|---:|---:|
| cruise_control | 637.1 | 2.2 |
| lane_follow | 599.5 | 1.4 |
| static_avoidance | 395.9 | 0.4 |
| overtaking | 218.6 | 96.9 |
| cut_in | 190.3 | 0.1 |
| lane_change | 191.4 | 0.6 |
| sudden_brake_ahead | 135.4 | 38.3 |

### Phase 5 — Dreamer (5k step, scenario-specific best H ∈ {15, 50})
| 시나리오 | best H | mean reward | PPO 대비 |
|---|---|---:|---:|
| cruise_control | 15 | 127.4 | 0.20× |
| lane_follow | 15 | 159.5 | 0.27× |
| static_avoidance | 15 | 118.7 | 0.30× |
| overtaking | 15 | 65.3 | 0.30× |
| cut_in | **50** | 66.7 | 0.35× |
| lane_change | **50** | 62.7 | 0.33× |
| sudden_brake_ahead | **50** | 66.2 | 0.49× |
| **AVG** | mixed | **95.2** | **0.28×** |

### Phase 6.A — SkillRunner + RuleBasedSelector (4-key obs, 5 ep)
7개 PPO 4-key 체크포인트를 SkillLibrary에 등록하고 룰 기반 selector로 step별 dispatch.

| 시나리오 | runner | 단일 모델 | 차이 |
|---|---:|---:|---:|
| lane_follow | 596.7 | 596.8 | -0.0% |
| cruise_control | 635.1 | 638.7 | -0.6% |
| static_avoidance | 375.6 | 395.0 | -4.9% |
| lane_change | 190.9 | 190.4 | +0.3% |
| overtaking | **256.6** | 164.2 | **+56.3%** |
| sudden_brake_ahead | 85.1 | 184.0 | **-53.8%** |
| cut_in | **180.3** | 90.6 | **+99.0%** |

해석: cut_in/overtaking은 룰 selector가 단일 모델의 over-specialization을 깨고 더 잘함. 반면 sudden_brake_ahead에서 selector가 "장애물이 아직 멀다(front_min ≥ 0.09)"고 판단해 lane_follow를 65% 호출 → 단일 모델은 미리 감속을 학습했지만 selector는 그 시점을 못 잡음. 이 실패 패턴이 Phase 6.B (학습 기반 selector) 동기.

### Phase 7–8 — 세종 실제 도로 `A*` 통합 · NuPlan-style CLS · Obs-aware 제한속도 (2026-05)
국토부 MOCT ITS 표준노드링크 데이터(`1,338` 노드 / `2,035` 엣지)에서 **`A*`로 세종시청 → 정부청사 1동 경로(32개 병합 링크, 약 5.6 km)**를 추출해 closed-loop 평가를 구축하고, **NuPlan-style CLS (`RC + infraction + TTC + comfort`)** 지표를 도입했습니다.

| 단계 | 도착률 | 충돌 | 이탈 | 속도위반 | `ttc_p10` | `jerk_rms` | **`CLS`** | 비고 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Phase 6.B v2 (이전 도착률 best) | 24/32 (75.0%) | — | — | 69% | 0.42 s | 2.03 | 0.012 | `CLS` 기준 안전성 취약 |
| Phase 7-B (`nb_noise`) | 8/32 (25.0%) | 8 | 16 | 62% | 2.90 s | 4.92 | 0.064 | 실제 도로 전이 베이스라인 |
| Phase 8.2-v2 iter 1 (`ego_state[5]` 추가) | 10/32 (31.3%) | 7 | 15 | 51% | 3.51 s | 5.40 | 0.116 | range `(8,25)` |
| Phase 8.2-v2 iter 2 (`start_v` + reward clip) | 24/32 (75.0%) | 5 | 3 | 42% | 3.96 s | 1.73 | 0.432 | range `(5,15)` |
| **Phase 8.2-v2 iter 3 (narrow_road 튜닝)** | **24/32 (75.0%)** | 7 | **1** | **21.6%** | **4.61 s** | 2.84 | **0.462** | range `(3,13)`, penalty `-1.5` |

> **핵심 인사이트**: 고정 제한속도 페널티(Phase 8.2 v1)는 도착률이 `72%→38%`로 붕괴했습니다. 원인이 **"관측(`ego_state`)에 제한속도가 없는 문제"**임을 진단해 6번째 채널(`speed_limit_norm`) + 초기속도 매칭 + 속도 보상 클리핑을 적용하자, 이전 best(Phase 6.B v2) 대비 **`ttc_p10` 11× 안전 · `CLS` 38× 향상**을 달성했습니다.

### Phase 9 — TTC 경성 안전 필터(`TTCSafetyShield`) & C++17 미니 포팅 (2026-12)

#### 9.1 `TTCSafetyShield` (`src/agent/skills/safety_shield.py`)
재학습 없이 frozen `Phase 8.2-v2 iter 3` 체크포인트 위에 정책 독립적(policy-agnostic) 안전 필터(`--safety-shield`)를 씌워 동일 세종 32개 링크를 비교했습니다. (`tests/agent/skills/test_safety_shield.py` 5/5 통과)

| 지표 | `iter 3` (No Shield) | **`iter 3` + `TTCSafetyShield`** | 변화 |
|---|---:|---:|---|
| 도착률 | 24/32 (75.0%) | **26/32 (81.2%)** | **+6.2%p (+2 링크)** |
| 충돌 / 이탈 | 7 / 1 | **5 / 1** | **충돌 -29%** |
| Route completion | 0.803 | **0.838** | **+0.035** |
| 속도위반 스텝 비율 | 21.6% | **12.1%** | **-9.5%p (-44% rel)** |
| `ttc_p10` 평균 | 4.61 s | **5.60 s** | **+0.99 s (더 안전)** |
| **`CLS score`** | 0.462 | **0.506** | **+9.5%** |
| `jerk_rms` 평균 | 2.84 m/s³ | 15.61 m/s³ | 트레이드오프(하단 참고) |

> **트레이드오프 진단**: 임계값 기반 즉시 제동(`TTC < 2.0 s`, `limit × 1.02`)이라 도착률·충돌·속도위반·`TTC`·`CLS`가 모두 개선되는 대신 `jerk_rms`가 상승합니다. 후속으로는 브레이크 변화율 제한(rate limiter)과 히스테리시스로 승차감 저하를 줄일 수 있습니다.

```powershell
python scripts/eval_sejong_route.py --selector rule --no-road-boundary `
  --ckpt-root runs/12_phase8_speed_limit_v2 --ckpt-suffix v2_iter3 --safety-shield
```

#### 9.2 C++17 `A*` 경로 탐색 & 이탈 감지 미니 포팅 (`cpp/`)
세종 ITS 그래프(`1,338` 노드 / `2,035` 엣지) 기반 **`A*` 최단 경로 + 전방 윈도우 세그먼트 투영 맵매칭 + 연속 히스테리시스 이탈 감지**를 외부 의존성 없는 표준 C++17(`cpp/route_planner.{hpp,cpp}`, `cpp/benchmark.cpp`, `cpp/CMakeLists.txt`)로 포팅하고, 동일 경로(`57` 노드 / `5,630.78 m`, 재경로 트리거 `90`회 일치)로 비교했습니다.

| 워크로드 | Python / NetworkX | **C++17 (`g++ -std=c++17 -O3`, WSL)** | 배속 |
|---|---:|---:|---:|
| `A*` × 100 쿼리 | 32.10 ms (평균 `320.95 µs`, p95 `431.30 µs`) | **0.67 ms** (평균 `6.73 µs`, p95 `6.35 µs`) | **~48×** |
| 위치 매칭 + 이탈 감지 × 10,000 | 39.18 ms (평균 `3.92 µs`) | **0.26 ms** (평균 `0.03 µs`) | **~151×** |

빌드·실측 방법은 [`cpp/README.md`](./cpp/README.md) 참조. *(WSL `g++ -std=c++17 -O3 -Wall -Wextra -Wpedantic` 경고 0건 통과.)*

### Phase 10 — 실주행 로그(`real_AV`) 기반 옵트인 교정 (2026-12-21)
세종 테스트베드 실주행 버스 로그(814초, RTK·IMU·CAN·LiDAR·V2X)의 집계 수치만 반영한 옵트인 개선(`pytest 334 passed`, 원본 데이터 비공개·미포함):

| 항목 | 변경 요약 | 검증 |
|---|---|---|
| **P1** 차량 운동학 | `VehicleParams` 조향 지연 큐(`steer_delay_s`), 언더스티어(`L_eff = L + K_us·v²`), `configs/vehicle/bus_sejong.yaml` | `test_vehicle_real_av.py` 4/4 |
| **P2** 상대속도 안전 필터 | `TTCSafetyShield(mode="relative")`: EMA `closing_speed`, 히스테리시스(2.0/2.5 s), 브레이크 rate limiter | 세종 32링크 도착 `81.2%` / 충돌 `7→5` 유지, `jerk_rms` `15.61→12.62` (**-19.2%**) |
| **P3** 도로변 정적 구조물 | `RoadConfig.roadside_clutter_density` (차로 바깥 1~3 m, raycast 전용) | 28빔 적중률 `density=1.00 → 81.4%` |
| **P4** RSSM 물리 사전구조 | `RSSMConfig.physics_prior=True`: differentiable bicycle prior + 잔차 학습 | `test_physics_prior.py` 2/2 |
| **P5** 오프라인 실증 스크립트 | `scripts/eval_offline_real.py` (비공개 파생 로그 CLI 인자 입력, 리포트/산점도 출력) | `test_eval_offline_real.py` 1/1 |

상세 분석은 `PLAN.md` Phase 3–10, `report/PROJECT_LEVEL_ASSESSMENT.md`, `runs/12_phase8_speed_limit_v2/REPORT.md` 참조.

---

## 관련 문서
- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — 모듈/인터페이스 상세
- [`PLAN.md`](./PLAN.md) — Phase별 산출물 + iteration 진행 기록
- [`CLAUDE.md`](./CLAUDE.md) — Claude Code 작업 컨벤션 (한국어)

---

## 라이선스

내부 학습/연구용 프로젝트.
