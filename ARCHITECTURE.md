# ARCHITECTURE.md — 시스템 구조

## 1. 설계 철학

### 1.1 학습 대상의 명확한 한정
**학습은 만능이 아니다.** 잘 풀린 고전 알고리즘이 있는 영역(global path planning)은 학습으로 풀지 않는다. 학습은 다음 두 영역에 집중한다:
- **Control Layer**: 연속 제어 (조향각가속도, 엑셀, 브레이크)
- **Skill Layer**: 단위 태스크 (주차, 차선변경 등)

### 1.2 World Model 내장
에이전트는 외부 시뮬레이터에 의존하지 않고도 **자체적으로 미래를 예측**할 수 있어야 한다. 이를 통해:
- 짧은 horizon의 안전 체크 (충돌 회피)
- Sample-efficient 학습 (상상 속에서 rollout)
- 해석 가능성 (왜 그 행동을 선택했는지)

### 1.3 모듈화
환경 백엔드(highway-env vs 자체 시뮬레이터), 알고리즘(PPO vs SAC), 관측(raycast vs 픽셀)을 자유롭게 교체 가능하도록 인터페이스를 격리한다.

---

## 2. 전체 시스템 다이어그램

```
┌─────────────────────────────────────────────────────────────────┐
│                      [Mission Layer] 사람                       │
│              start: (x0, y0, θ0)  →  goal: (xg, yg)             │
└─────────────────────────────────────┬───────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                  [Plan Layer] 외주 (학습 X)                     │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │  A* / Dijkstra / RRT*                                   │   │
│   │  입력: 정적 맵, start, goal                             │   │
│   │  출력: waypoints = [(x1,y1), (x2,y2), ..., (xg,yg)]     │   │
│   └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────┬───────────────────────────┘
                                      │ waypoints
                                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                  [Skill Layer] 학습 (옵션)                      │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │  Skill Selector: 현재 상황에 맞는 스킬 선택            │   │
│   │  (Phase 1: 룰 기반, Phase 2: 메타 RL)                  │   │
│   │                                                         │   │
│   │  Skills: [차선유지, 차선변경, 추월, 주차, ...]         │   │
│   └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────┬───────────────────────────┘
                                      │ active_skill, sub_goal
                                      ▼
┌─────────────────────────────────────────────────────────────────┐
│            [Control Layer] 학습 (메인) + World Model            │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │  Observation Encoder                                    │   │
│   │  - raycast (16~32 빔)                                   │   │
│   │  - ego state (속도, 헤딩, 조향각)                       │   │
│   │  - sub_goal 정보                                        │   │
│   │           │                                             │   │
│   │           ▼                                             │   │
│   │  ┌──────────────────────────┐                           │   │
│   │  │   World Model (RSSM)     │                           │   │
│   │  │   - 잠재 상태 z          │                           │   │
│   │  │   - 결정성 상태 h        │                           │   │
│   │  │   - prior/posterior      │                           │   │
│   │  └──────────────────────────┘                           │   │
│   │           │                                             │   │
│   │           ▼                                             │   │
│   │  Actor (정책)  ──→  action: (조향각가속도, 엑셀, 브레이크)│   │
│   │  Critic (가치) ──→  V(s)                                │   │
│   └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────┬───────────────────────────┘
                                      │ action ∈ ℝ³
                                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                      [Environment]                              │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │  Vehicle (Bicycle Model)                                │   │
│   │  World (도로, 정적/동적 장애물)                         │   │
│   │  Sensors (raycast)                                      │   │
│   │  Reward Function                                        │   │
│   └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                                      │
                                      └──→ obs, reward, done
```

---

## 3. 주요 컴포넌트 상세

### 3.1 Environment

#### 3.1.1 Vehicle (`src/env/vehicle.py`)
**Kinematic Bicycle Model** + 조향 동역학:

```
상태: (x, y, θ, v, δ)
  - x, y: 위치 (월드 좌표)
  - θ: 헤딩 (rad)
  - v: 속도 (m/s)
  - δ: 조향각 (rad)

입력: (a_δ, a_throttle, a_brake)
  - a_δ ∈ [-1, +1]: 조향 각가속도
  - a_throttle ∈ [0, 1]: 엑셀
  - a_brake ∈ [0, 1]: 브레이크

업데이트 (Δt = 0.05s 기준):
  δ_new = clip(δ + a_δ · max_steer_rate · Δt, -δ_max, +δ_max)
  a = throttle_force · a_throttle - brake_force · a_brake - drag·v²
  v_new = max(0, v + a · Δt)
  θ_new = θ + (v / L) · tan(δ) · Δt    # L: wheelbase
  x_new = x + v · cos(θ) · Δt
  y_new = y + v · sin(θ) · Δt
```

**왜 조향 "각가속도"인가**: 사람이 운전대를 즉시 90도로 돌릴 수 없듯, 조향각 변화율에 제한을 두면 학습된 정책이 더 부드럽고 사실적이 된다.

#### 3.1.2 World (`src/env/world.py`)
- 도로(Polygon), 차선(LineString), 정적 장애물(Polygon), 동적 장애물(Vehicle)
- `shapely`로 충돌 검사

#### 3.1.3 Sensors (`src/env/sensors.py`)
**Raycast 센서** (1인칭 시점):
- 차량 헤딩 기준 ±90° 범위에 N개 광선 (기본 16개)
- 각 광선은 가장 가까운 장애물까지의 거리 반환
- 정규화: `[0, 1]` (max_range = 50m)

**Ego State**: 속도, 헤딩, 현재 조향각, sub_goal까지의 상대 위치/각도

#### 3.1.4 Scenarios (`src/env/scenarios/`)
각 스킬별 시나리오 정의. Pydantic 모델로 직렬화 가능.

```python
class ScenarioConfig(BaseModel):
    name: str
    map_size: tuple[float, float]
    road_layout: RoadLayout
    static_obstacles: list[Obstacle]
    dynamic_obstacles: list[DynamicObstacleSpec]
    start_pose: Pose
    goal_pose: Pose
    max_steps: int
    reward_config: RewardConfig
```

### 3.2 Planner (`src/planner/`)
- **A***: 그리드 기반 글로벌 경로 계획
- **Waypoint Generator**: A* 출력을 차량이 따라가기 좋은 부드러운 경로로 변환 (cubic spline)
- **순수 함수**: 학습과 무관, 환경 초기화 시 한 번만 호출

### 3.3 Agent

#### 3.3.1 World Model (`src/agent/world_model/`)
**RSSM (Recurrent State-Space Model)** — Dreamer 시리즈의 핵심:

```
Observation o_t  ──→  Encoder  ──→  embedding e_t
                                     │
                                     ▼
Hidden h_{t-1} ──→  GRU(h_{t-1}, z_{t-1}, a_{t-1})  ──→  h_t
                                     │
                                     ├──→  Prior:    p(z_t | h_t)
                                     └──→  Posterior: q(z_t | h_t, e_t)

Decoders (보조 손실):
  - Reconstruction: ô_t = decode(h_t, z_t)
  - Reward:         r̂_t = reward_head(h_t, z_t)
  - Continue flag:  ĉ_t = continue_head(h_t, z_t)

학습 목적함수:
  L = L_recon + L_reward + L_continue + KL(q || p)
```

**활용**:
1. 실제 환경 rollout으로 World Model 학습
2. World Model 안에서 imagination rollout → Actor/Critic 학습
3. 추론 시 짧은 horizon planning (옵션)

#### 3.3.2 Policy (`src/agent/policy/`)
- **Phase 1**: Stable-Baselines3의 PPO (Beta 분포 정책)
- **Phase 2**: SAC (off-policy, World Model imagination과 결합 가능)
- **Phase 3**: Dreamer-style Actor-Critic (World Model 기반)

#### 3.3.3 Skills (`src/agent/skills/`)
각 스킬은 독립적인 정책 + 진입/종료 조건:

```python
class Skill(Protocol):
    name: str

    def can_activate(self, obs: Observation) -> bool: ...
    def is_complete(self, obs: Observation) -> bool: ...
    def act(self, obs: Observation) -> Action: ...
```

### 3.4 Training (`src/training/`)
- 환경 벡터화 (multi-env parallel)
- 체크포인트 관리 (best, latest, periodic)
- TensorBoard 로깅
- 평가 콜백 (학습 중 주기적 evaluation)

### 3.5 Visualization (`src/visualization/`)
- **Pygame Renderer**: 실시간 시뮬레이션 표시
- **Replay Player**: 저장된 trajectory 재생
- **Debug Overlay**: raycast 시각화, World Model 예측 vs 실제 비교

---

## 4. 데이터 흐름

### 4.1 학습 파이프라인
```
1. (옵션) Human Driving Data 수집
   scripts/play_human.py → data/trajectories/*.parquet

2. (옵션) Behavioral Cloning Pretraining
   src/training/train_bc.py
   → data/trajectories → policy 초기 가중치

3. RL Training (PPO 또는 SAC)
   src/training/train_rl.py
   → 시뮬레이터 rollout → policy 업데이트

4. (Phase 2+) World Model Training
   src/training/train_wm.py
   → 시뮬레이터 데이터 → RSSM 학습

5. (Phase 3+) Dreamer-style Joint Training
   src/training/train_dreamer.py
   → WM imagination → Actor/Critic 학습
```

### 4.2 추론 파이프라인
```
1. Mission 입력 (start, goal)
2. Planner → waypoints
3. Loop:
   a. Sensors → observation
   b. (옵션) Skill Selector → active_skill
   c. Policy → action
   d. Vehicle Step → 새로운 상태
   e. 충돌/도착 체크
```

---

## 5. 인터페이스 (변경 시 주의)

### 5.1 Gym 인터페이스
```python
class DrivingEnv(gymnasium.Env):
    observation_space: Dict({
        "raycast": Box(0, 1, (28,)),  # default ADAS suite
        "ego_state": Box(-1, 1, (6,)),  # [v, sin(θ), cos(θ), δ, lane_offset, speed_limit_norm]
        "goal_relative": Box(-1, 1, (3,)),  # [Δx, Δy, Δθ] (normalized)
        "lane_sense": Box(-1, 1, (5,)),  # [dist_left, dist_right, heading_vs_lane, curv, lane_idx]
    })
    action_space: Box(low=[-1, 0, 0], high=[1, 1, 1])

    def reset(self, *, seed=None, options=None) -> tuple[Obs, Info]: ...
    def step(self, action: np.ndarray) -> tuple[Obs, float, bool, bool, Info]: ...
```

### 5.2 World Model 인터페이스
```python
class WorldModel(Protocol):
    def encode(self, obs: Observation) -> torch.Tensor: ...
    def step(self, prev_state, prev_action, obs_embed=None) -> State: ...
    def imagine(self, init_state, policy, horizon: int) -> Trajectory: ...
```

---

## 6. 의존성 그래프

```
env/  ←──────  planner/  (env 초기화 시 waypoints 생성)
  │
  ├──  sensors → observation
  │
  ▼
agent/world_model/  ──→  agent/policy/
                              │
                              ▼
                         agent/skills/
                              │
                              ▼
                         training/  ──→  configs/  (YAML 로드)
                              │
                              ▼
                         visualization/  (학습 중/평가 시)
```

---

## 7. 주요 설계 결정 (Decision Log)

| # | 결정 | 이유 | 대안 |
|---|------|------|------|
| 1 | Plan은 학습 X (외주) | 검증된 알고리즘 존재, 학습 난도 절감 | end-to-end 학습 (학습 비용 ↑) |
| 2 | Bicycle model + 조향 각가속도 | 사실적, 부드러운 정책 학습 유도 | 즉시 조향 (단순하나 비현실) |
| 3 | Raycast (1인칭) | 가벼움, 학습 빠름, 1인칭 시점 충실 | 픽셀 CNN (사실적이나 학습 비용 ↑) |
| 4 | Phase 1 highway-env 베이스 | 빠른 부트스트랩, 검증된 환경 | 처음부터 자체 구현 (Phase 2로 미룸) |
| 5 | World Model = RSSM (Dreamer) | 잠재 공간 예측, sample efficient | World Model on Pixels (계산량 ↑) |
| 6 | Skill 단위 분리 학습 | 학습 안정성, 모듈화 | end-to-end (학습 어려움) |
