# PLAN.md — 단계별 개발 계획

> 각 Phase는 **"실행 가능한 산출물"** 을 목표로 한다.
> Phase 완료 = 데모 가능한 상태 + 테스트 통과 + 문서 갱신.

---

## Phase 0: 프로젝트 초기 세팅 (1~2일)

### 목표
개발 환경 구축, 폴더 구조 확정, 의존성 설치.

### 산출물
- [x] 폴더 구조 (`src/`, `configs/`, `tests/`, `scripts/`)
- [x] README.md, ARCHITECTURE.md, PLAN.md, CLAUDE.md
- [x] `pyproject.toml`, `requirements.txt`
- [x] `.gitignore`
- [ ] `.pre-commit-config.yaml`
- [x] 가상환경 설정 + 의존성 설치 검증 (`.venv` + cu128 PyTorch + dev deps)
- [x] `pytest` 실행 가능한 더미 테스트 1개 (실제로는 5개)

### 검증
```powershell
python -c "import gymnasium, highway_env, stable_baselines3, torch; print('OK')"
pytest tests/ -v
```

---

## Phase 1: 환경 베이스라인 — highway-env 기반 (3~5일)

### 목표
**highway-env를 기반으로** 첫 학습 파이프라인을 돌려 PPO 베이스라인 확보.
시스템 통합 검증이 주 목적이며, 환경 자체는 추후 자체 구현으로 교체.

### 산출물
- [x] `src/env/gym_env.py`: highway-env wrapping (LidarObservation 사용)
- [x] `src/training/train_ppo.py`: SB3 PPO 학습 스크립트
- [x] `src/training/evaluate.py`: 평가 + 비디오 녹화
- [x] `src/training/config.py`, `src/env/types.py`: Pydantic 설정/타입
- [x] `configs/training/ppo_highway_baseline.yaml`
- [x] `scripts/train.py`, `scripts/evaluate.py`
- [x] TensorBoard 로깅 동작 확인 (smoke test, `runs/smoke_test/PPO_1/`)
- [x] 평가 비디오 생성 (`runs/smoke_test/videos/eval-episode-{0,1}.mp4`)
- [x] 학습 결과: `highway-fast-v0` 50k step에서 rollout/ep_rew_mean 18.5→40.1, eval/best 86.9 도달, 평가 5에피소드 평균 47.4±30.8

### 검증
```powershell
python scripts/train.py --config configs/training/ppo_highway_baseline.yaml --steps 50000
# TensorBoard에서 episode_reward_mean 우상향 확인
```

### 주의사항
- 이 단계의 환경은 "임시"다. 인터페이스 추상화에 신경 쓸 것.
- `Phase 2`에서 자체 환경으로 교체 시 **Policy 코드는 변경 없어야** 한다.

---

## Phase 2: 자체 2D 시뮬레이터 구현 (1~2주)

### 목표
highway-env를 떠나 **자체 pygame 기반 시뮬레이터** 구축.
1인칭 raycast 센서, bicycle model + 조향 동역학 직접 구현.

### 2.1 차량 동역학 (`src/env/vehicle.py`)
- [x] Bicycle model 구현 (`Vehicle.step(action, dt)` + 순수함수 `kinematic_bicycle_step`)
- [x] 조향 명령 적분 (1차 적분; 진짜 각가속도는 향후 δ̇ state 추가 시 검토)
- [x] 단위 테스트 14개: 직진, 회전(원호 반지름), 가속, 감속, 마찰, 조향 한계/속도 제한, 액션 클립, dt 검증, 음수 속도 거부

### 2.2 World (`src/env/world.py`)
- [x] Pydantic: `RoadConfig`, `VehicleSize`, `StaticObstacle`, `IDMParams`, `DynamicVehicleSpec`
- [x] Shapely 기반 충돌 검사 (`World.collides_with_obstacle`, `World.is_off_road`)
- [x] 동적 IDM 차량 (`idm_acceleration` + `IDMVehicle` + `World.step`)
- [x] **현재 단순화 (A 안)**: 직선 N차선, 차선 변경 없는 follower-only IDM. Phase 3에서 곡선/교차로/주차로 확장 (B).
- [x] 단위 테스트 19개 (RoadConfig, oriented_box, 정적/동적 충돌, off-road, IDM free-flow / following / gap response, World.step/reset, 차선 분리)

### 2.3 Sensors (`src/env/sensors.py`)
- [x] **다중 센서 스테이션** 설계 (`RaySensorConfig`, `SensorSuite` Pydantic) — body-frame origin offset, heading offset, FoV, 빔수, max_range
- [x] **ADAS 프리셋** (`default_adas_suite`): front_long(±15°, 8빔, 150m) + front_left/right_corner(±45°, 6빔, 60m) + rear_center(±75°, 8빔, 50m) = **28 빔**
- [x] **Uniform 360°** 프리셋 (`default_uniform360_suite`)
- [x] `cast_ray`/`cast_sensor`/`cast_suite` (Shapely LineString.intersection)
- [x] `World.collision_polygons(include_road_boundary=True)` (정적 + 동적 + 4벽)
- [x] **Ego state 5-dim**: `[v_norm, sin θ, cos θ, δ_norm, lane_offset_norm]`
- [x] **Goal relative 3-dim** (ego frame): `[Δx_norm, Δy_norm, Δθ_norm]` with angle wrap
- [x] 단위 테스트 20개: 알려진 벽 거리, 멀티 obstacle 최근접, 헤딩/오프셋 회전, ADAS 28빔 합산, ego/goal 정규화·래핑·클립

### 2.4 Gym 인터페이스 (`src/env/gym_env.py`)
- [ ] `gymnasium.Env` 구현
- [ ] observation_space, action_space 정의
- [ ] reset, step, render

### 2.5 시각화 (`src/visualization/pygame_renderer.py`)
- [ ] 도로, 차량, 장애물 렌더링
- [ ] Raycast 디버그 오버레이
- [ ] FPS 표시, 현재 reward 표시

### 2.6 키보드 운전 (`scripts/play_human.py`)
- [ ] 방향키/WASD 입력 → action
- [ ] Trajectory 자동 저장 (parquet 형식)
- [ ] BC 데이터셋 구축 시작

### 검증
- 자체 환경으로 Phase 1의 PPO를 동일 인터페이스로 재실행
- 학습 곡선 비교 (highway-env vs 자체 환경)

---

## Phase 3: 시나리오 다각화 — 8가지 스킬 환경 (1~2주)

### 목표
각 스킬에 대한 시나리오 정의 + 시나리오별 보상 함수 설계.

### 3.1 시나리오 구현 (`src/env/scenarios/`)

각 시나리오는 `ScenarioConfig`로 정의되며, 다음 항목 포함:
- 맵 레이아웃, 시작/목표 위치, 정적/동적 장애물, 보상 함수, 종료 조건

| 우선순위 | 시나리오 | 파일 |
|---------|---------|------|
| 1 | 차선 유지 | `lane_follow.py` |
| 2 | 속도 제어 | `cruise_control.py` |
| 3 | 정적 장애물 회피 | `static_avoidance.py` |
| 4 | 차선 변경 | `lane_change.py` |
| 5 | 추월 | `overtaking.py` |
| 6 | 교차로 통과 | `intersection.py` |
| 7 | 합류 | `merging.py` |
| 8 | 평행 주차 | `parallel_parking.py` |
| 9 | 직각 주차 | `perpendicular_parking.py` |

### 3.2 보상 함수 설계
공통 패턴:
```python
reward = (
    + w_progress * Δdistance_to_goal       # potential-based shaping
    + w_speed    * speed_reward
    - w_collision * collision_indicator    # 큰 음수
    - w_lane_dev  * lane_deviation          # 차선 이탈 페널티
    + w_arrival   * arrival_indicator       # 도착 시 큰 양수
    - w_time      * 1.0                     # 시간 페널티
    - w_jerk      * |Δaction|               # 부드러운 제어 유도
)
```

각 시나리오마다 가중치를 별도 튜닝.

### 3.3 PPO 베이스라인 학습
- 각 시나리오별로 PPO 학습 → 결과 표 작성
- 어떤 시나리오가 어렵고, 왜 어려운지 분석 (보고서 형태로 `notebooks/`에)

### 산출물
- [ ] 9개 시나리오 환경 구현
- [ ] 각 시나리오별 PPO 학습 결과 (성공률, 평균 reward)
- [ ] `notebooks/phase3_baseline_analysis.ipynb`

---

## Phase 4: World Model 도입 — RSSM 구현 (2~3주)

### 목표
**Dreamer 스타일 RSSM** 구현 및 학습.
에이전트가 자신의 위치와 미래 상황을 잠재 공간에서 시뮬레이션할 수 있게 한다.

### 4.1 RSSM 구현 (`src/agent/world_model/rssm.py`)
- [ ] Encoder: observation → embedding
- [ ] Recurrent dynamics: GRU로 hidden state 업데이트
- [ ] Prior/Posterior 분포 (Gaussian)
- [ ] Decoder: latent → observation reconstruction
- [ ] Reward head, Continue head

### 4.2 학습 루프 (`src/training/train_wm.py`)
- [ ] Replay buffer로부터 시퀀스 샘플링
- [ ] Reconstruction loss + Reward loss + KL divergence
- [ ] TensorBoard에 imagination rollout 시각화

### 4.3 검증
- [ ] World Model의 다음 프레임 예측 정확도 측정
- [ ] Imagination rollout vs 실제 rollout 비교 시각화 (`notebooks/`)
- [ ] 단위 테스트: 학습된 모델로 N step 예측 → 발산하지 않음

### 산출물
- [ ] RSSM 모듈 + 학습 스크립트
- [ ] 학습된 World Model 체크포인트
- [ ] 시각화 노트북

---

## Phase 5: Dreamer-style Joint Training (2~3주)

### 목표
World Model의 imagination rollout 안에서 Actor/Critic 학습.
실제 환경 step을 줄이고 sample efficiency 극대화.

### 5.1 구현 (`src/training/train_dreamer.py`)
- [ ] Actor (정책) + Critic (가치 함수)
- [ ] World Model 상에서 H step imagination rollout
- [ ] λ-return 계산 → Actor/Critic 업데이트
- [ ] Actor entropy bonus

### 5.2 비교 실험
- [ ] 동일 환경 step 수에서 PPO vs Dreamer 학습 곡선 비교
- [ ] Sample efficiency 정량 비교 (성공률 도달까지 필요한 step 수)

### 산출물
- [ ] Dreamer 학습 스크립트
- [ ] 비교 실험 결과 (`notebooks/phase5_dreamer_vs_ppo.ipynb`)

---

## Phase 6: Skill Library 구축 + Skill Selector (2주)

### 목표
각 스킬을 독립 학습된 모듈로 만들고, 상황에 맞는 스킬을 선택하는 메타 컨트롤러 추가.

### 6.1 스킬 모듈 (`src/agent/skills/`)
- [ ] `Skill` 추상 클래스 (`can_activate`, `is_complete`, `act`)
- [ ] 스킬별 학습된 정책 로드
- [ ] 스킬 간 전환 시 부드러운 핸드오프

### 6.2 Skill Selector
- [ ] **Phase 6.A**: 룰 기반 (예: 앞에 막힌 차 + 옆 차선 비어있음 → 차선변경 스킬 호출)
- [ ] **Phase 6.B**: 학습 기반 (메타 RL, options framework)

### 6.3 통합 시나리오
- [ ] 다중 스킬이 필요한 긴 시나리오 (예: 출발 → 차선변경 → 추월 → 차선복귀 → 도착)
- [ ] 종단간 성공률 측정

---

## Phase 7: 평가 및 분석 (1주)

### 목표
프로젝트 전체 평가, 분석, 문서화.

### 산출물
- [ ] `EVALUATION.md`: 모든 시나리오 × 모든 알고리즘 결과 표
- [ ] 실패 케이스 분석 (어떤 상황에서 모델이 실패하는지 정성적 분석)
- [ ] World Model 해석성 분석 (잠재 공간 시각화 등)
- [ ] 최종 데모 비디오

---

## 일정 요약 (참고)

| Phase | 기간 | 누적 |
|-------|------|------|
| 0. 세팅 | 1~2일 | 2일 |
| 1. highway-env 베이스라인 | 3~5일 | 1주 |
| 2. 자체 시뮬레이터 | 1~2주 | 3주 |
| 3. 시나리오 다각화 | 1~2주 | 5주 |
| 4. World Model | 2~3주 | 8주 |
| 5. Dreamer Joint Training | 2~3주 | 11주 |
| 6. Skill Library | 2주 | 13주 |
| 7. 평가 | 1주 | 14주 |

**총 예상**: 약 3~3.5개월 (개인 프로젝트 페이스 기준).
필요시 Phase 6, 7은 옵션으로 분리 가능.

---

## Risk Log

| Risk | 영향 | 대응 |
|------|------|------|
| World Model이 발산 (학습 불안정) | Phase 4 지연 | KL annealing, 더 작은 모델로 시작 |
| Reward shaping이 reward hacking 유발 | Phase 3 결과 왜곡 | Sparse + potential-based로 점진 이행 |
| 자체 시뮬레이터 충돌 검사 버그 | 학습 결과 신뢰도 ↓ | Phase 2에서 단위 테스트 강화 |
| Sample efficiency 부족 (학습 시간 과다) | 전체 일정 지연 | SAC + HER 도입 검토 |
| GPU 메모리 부족 | World Model 학습 불가 | 배치 크기 ↓, gradient accumulation |

---

## Open Questions

1. **Skill Selector**의 첫 구현은 룰 기반으로 충분한가, 아니면 처음부터 학습 기반으로 갈 것인가?
2. **Behavioral Cloning** 데이터를 얼마나 모을 것인가? (직접 운전이 시간 소모적)
3. **Domain randomization**(맵, 장애물 무작위화)을 어느 단계에서 도입할 것인가?
4. **멀티 에이전트** 시나리오 (여러 학습된 차량 동시 주행)는 범위에 포함할 것인가?
