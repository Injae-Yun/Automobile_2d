# Autonomous Driving 2D — 강화학습 기반 자율주행 에이전트

> 2D 환경에서 자율주행 에이전트를 학습시키는 연구·교육용 프로젝트.
> Plan은 고전 알고리즘(A*)에 외주를 주고, **AI는 "주어진 경로 위에서의 안전·효율적 주행"** 과
> **"단위 스킬(주차, 차선변경 등) 수행"** 에 집중합니다.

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

상세 분석은 `PLAN.md` Phase 3–6 참조. 다음 단계는 Phase 6.B에서 룰 cascade를 작은 분류기로 대체.

---

## 관련 문서
- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — 모듈/인터페이스 상세
- [`PLAN.md`](./PLAN.md) — Phase별 산출물 + iteration 진행 기록
- [`CLAUDE.md`](./CLAUDE.md) — Claude Code 작업 컨벤션 (한국어)

---

## 라이선스

내부 학습/연구용 프로젝트.
