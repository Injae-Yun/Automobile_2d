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

### 2.4 Gym 인터페이스 (`src/env/driving_env.py`)
- [x] `DrivingEnv(gymnasium.Env)` 구현 (Vehicle + World + sensors 통합)
- [x] **observation_space**: `Dict({raycast (28,), ego_state (5,), goal_relative (3,)})` (CLAUDE.md §11 규약)
- [x] **action_space**: `Box(low=[-1,0,0], high=[1,1,1])` 3-D 연속
- [x] reset/step/render/close API; `super().reset(seed)` 통과
- [x] sim_frequency / policy_frequency 분리 → 매 step에서 `sub_steps`만큼 물리 substep
- [x] **종료 조건**: 충돌 / off-road / 도착(goal_radius) → terminated; max_steps → truncated
- [x] **보상 (YAML 가중치, ScenarioConfig.rewards)**: progress(potential-based) + speed + collision + lane_dev + arrival + time + jerk
- [x] `src/env/scenarios/{types.py, lane_follow.py}` 추가; ScenarioConfig 단일 출처
- [x] **검증**: SB3 `check_env` 통과, MultiInputPolicy로 PPO 128step 학습 smoke (`tests/training/test_driving_env_sb3.py`)
- [x] 단위 테스트 11개 + 통합 2개 (총 75/75)

### 검증
- [x] 자체 환경으로 SB3 PPO 학습 실행 가능 (인터페이스 호환 확인)
- [ ] Phase 1 highway-env baseline과 학습 곡선 정량 비교 (선택; 본 학습 시간 필요)

### 2.5 시각화 (`src/visualization/pygame_renderer.py`)
- [x] 도로/차선(점선)/IDM 차량/정적 장애물/ego(헤딩 화살표) 렌더링
- [x] Raycast 디버그 오버레이 (hit=노랑, miss=연노랑; 28빔 모두)
- [x] HUD: speed / reward / step / dist_to_goal
- [x] 두 모드: `rgb_array` (offscreen, training 평가 비디오용) + `human` (창 표시)
- [x] env/는 pygame 비의존 — `DrivingEnv.render()`에서 lazy import
- [x] 단위 테스트 5개 (offscreen shape, raycast 오버레이, 정적 장애물, env 통합)

### 2.6 키보드 운전 (`scripts/play_human.py`)
- [x] WASD/방향키 → 3-D action; R = 리셋, Q/ESC = 종료
- [x] Trajectory 자동 저장 (parquet, 14 컬럼) — 에피소드 종료/리셋/quit 시
- [x] `src/data/trajectory.py` 분리 — 향후 BC 학습에서 동일 스키마 로드
- [x] 단위 테스트 4개: 빈 rows None 반환, 스키마 검증, 컬럼 누락 거부, 파일명에 step 수 포함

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
- [x] **7개** 직선 도로 시나리오: lane_follow, cruise_control, static_avoidance, lane_change, overtaking, **sudden_brake_ahead** (B1), **cut_in** (B2)
- [x] 시간 기반 IDM 스크립팅: `BrakeEvent`, `LaneChangeEvent` (Pydantic) → `World._sim_time` + 자동 트리거
- [x] IDM 차량 측면 이동 지원 (`LATERAL_LANE_CHANGE_SPEED=1.5 m/s`)
- [x] IDM 가속도 ±[8, 5] m/s² 클램프 (v_desired 급락 시 폭발 방지)
- [x] 중앙 레지스트리 (`src/env/scenarios/registry.py`) + `make_scenario(name)` 통합 진입점
- [x] 모든 시나리오에 대해 SB3 `check_env` + 짧은 rollout + 초기 상태 안전성 자동 검증 (32 테스트)
- [x] `play_human.py` `--scenario` 인자가 7개 모두 받음 (`choices=sorted(SCENARIOS)`)
- [ ] **나머지 시나리오 (intersection, merging, parallel/perpendicular parking + 분류표 C/D 그룹)** — World 레이어 곡선/교차로/주차 확장 (B 안) 필요. 별도 iteration.
- [x] **PPO 학습 파이프라인을 self-built `DrivingEnv`에 연결** (Phase 3 iter 2):
  - `PPOConfig.scenario_name` 추가 → 자동 dispatch (`MultiInputPolicy` for Dict obs, `MlpPolicy` for highway Box)
  - `train_ppo()` / `evaluate_and_record()` 둘 다 backend 무관하게 작동
  - `scripts/train.py --scenario-name <name>` CLI override
  - `configs/training/ppo_self_built_default.yaml` 기본 템플릿
  - smoke test (`test_train_ppo_scenario_mode_smoke`) — 128 step 학습 + checkpoint 저장 검증
- [x] **Reward weights 완전 YAML 화** (Chunk A, CLAUDE.md §5.5 준수):
  - `configs/rewards/<scenario>.yaml` 7개 — per-scenario 기본 가중치
  - `src/env/scenarios/rewards.py::load_default_rewards()` — 등록 시점에 자동 적용
  - 시나리오 factory에서 `rewards=RewardWeights(...)` 모두 제거
  - `PPOConfig.reward_weights: dict[str, float]` 부분 override (실험 단위 튜닝)
  - validators: 알 수 없는 키 거부, highway 모드에서 override 거부
  - `cfg.resolve_reward_weights()`, `cfg.resolve_scenario()` 머지 + 검증
  - **`runs/<name>/config.yaml`** 저장 (이전 `config.json`) — resolved 가중치 포함, 재현 1:1 가능
  - 9 새 단위 테스트 (loader + override 머지 + 거부)
- [x] **VehicleParams + HumanControl 도 YAML로** (Chunk B):
  - `PPOConfig.vehicle_params: VehicleParams = VehicleParams()` — RL/eval/play 공통 차량 동역학
  - `HumanControl(steer_scale, auto_center_steering)` 신규; `PPOConfig.human_control` 필드
  - `train_ppo` / `evaluate`가 `cfg.vehicle_params` DrivingEnv에 전달
  - `play_human.py --config <yaml>` 지원, CLI > YAML > default 우선순위, `--auto-center`/`--no-auto-center` `BooleanOptionalAction`
  - 세션 시작 시 `<output_dir>/session_<ts>.yaml` 사이드카 저장 (scenario_name + human_control + vehicle_params + seed)
  - 8 새 테스트 (vehicle_params/human_control 부분 override, 범위 검증, sidecar 라운드트립)
- [x] **각 시나리오별 50k step PPO 학습 결과** (Phase 3 iter 3, batch ~21분 / CPU):
  - `scripts/train_all_scenarios.py` — 직렬 batch 트레이너, 시나리오별 학습+평가, `runs/batch_summary.yaml` 증분 저장
  - `runs/<scenario>_baseline/` 7개 디렉터리 (best_model.zip + config.yaml + tb logs + eval videos)
  - 평균 reward (5 episode eval, 결정론적 환경): cruise_control **641.5**, lane_follow **602.1**, static_avoidance **397.6**, overtaking **297.0**, lane_change **191.5**, sudden_brake_ahead **185.7**, cut_in **125.2**
  - 학습 시간 165~200s/시나리오, 모두 성공 (failures: 0)
  - **Known limitation**: `std_reward=0.0` — DrivingEnv 결정론적(reset 무작위화 없음). iter 4 곡률 도입으로 자동 해소.
- [x] **사인파 곡선 도로 + per-episode 무작위화** (Phase 3 iter 4, World v1.1):
  - `RoadCurvature(amplitude_range, wavelength_range, randomize_phase)` Pydantic — `RoadConfig.curvature` 필드 (기본 amplitude_range=(0,0)이라 backward-compat)
  - `World.reset(rng)` 시 (A, λ, φ) 시드 기반 균등 샘플 → `centerline_offset(x) = A·sin(2π x/λ + φ)` 매 episode 다른 도로
  - 곡선 인지: `World.lane_center_y_at(lane, x)`, `idm_world_y(veh)`, `centerline_tangent_angle(x)`, 곡선 `_road_poly`(5m 샘플), 곡선 boundary walls(raycast가 곡선 도로를 봄)
  - **시나리오 좌표는 "차선 좌표계"로 통일**: 정적 장애물(`StaticObstacle.center_y`), ego start, goal 모두 lane-frame으로 기록되고 World/DrivingEnv가 reset 시점에 `centerline_offset(x)` + 탄젠트 자동 적용 → 곡률 켜도 obstacle/start/goal이 항상 차선을 따라 이동
  - DrivingEnv: gym `np_random`을 World.reset에 전달 → 시드 재현, lane_offset 계산 시 centerline 차감 (직선 좌표계 기준 평가), `_world_goal_x/y/theta` 곡률 보정
  - `ego_state_vector(curvature_offset_y=...)` — lane_offset_norm이 곡률 보정 후 정확
  - Renderer: 곡선 차선 분리선/도로 다각형, IDM 곡선 좌표 반영
  - **7개 시나리오 모두 곡률 활성화**: cruise_control / lane_follow는 (0.5–3.0m, 80–200m), 나머지 5개(static_avoidance, lane_change, overtaking, sudden_brake_ahead, cut_in)는 짧은 도로 안전 마진 위해 (0.5–2.0m, 80–200m)
  - 9개 새 단위 테스트 + 전체 160 테스트 통과 + 7×5=35 시드 검증 (모든 obstacle/start/goal on-road)
- [ ] `notebooks/phase3_baseline_analysis.ipynb` — Phase 3 iteration 3 (선택, 결과 시각화/표 정리)
- [x] **iter 4 후속 batch 재학습** (`runs/<scenario>_curved_baseline/`, batch ~26.5분 / CPU):
  - `scripts/train_all_scenarios.py --run-suffix curved_baseline` → `runs/batch_summary_curved_baseline.yaml`
  - 비교 (mean_reward, **std_reward**):

    | scenario | straight | curved | Δ | std (curved) | 해석 |
    |---|---:|---:|---:|---:|---|
    | cruise_control | 641.5 | 637.1 | −4.4 | 2.2 | 곡률 적응 성공, 거의 동일 |
    | lane_follow | 602.1 | 599.5 | −2.6 | 1.4 | 곡률 적응 성공 |
    | static_avoidance | 397.6 | 395.9 | −1.7 | 0.4 | 곡률 적응 성공 |
    | lane_change | 191.5 | 191.4 | −0.1 | 0.6 | 곡률 적응 성공 |
    | cut_in | 125.2 | **190.3** | **+65.1** | 0.1 | 의외 상승 (곡선상 끼어들기 측면 운동이 다른 reward 분포 유발) |
    | sudden_brake_ahead | 185.7 | 135.4 | −50.3 | **38.3** | 일부 시드 실패 — 곡선 + 급제동 어려움 |
    | overtaking | 297.0 | 218.6 | −78.4 | **96.9** | 양극화: 시드의 ~3/5는 성공(~297), 2/5는 실패(~95–105) |
  - **`std_reward`가 의미 있는 값으로 회복** — 곡률 무작위화가 결정론 문제 자동 해소 ✓
  - 4개 시나리오는 곡률에도 거의 동일 성능 → 자체 환경 견고성 확인
  - 3개 시나리오(overtaking, sudden_brake_ahead, cut_in)는 추후 분석 대상 (특히 overtaking의 양극화)

---

## Phase 4: World Model 도입 — RSSM 구현 (2~3주)

### 목표
**Dreamer 스타일 RSSM** 구현 및 학습.
에이전트가 자신의 위치와 미래 상황을 잠재 공간에서 시뮬레이션할 수 있게 한다.

### 아키텍처 결정 (2026-05-09)
- **World Model = 단일 통합 RSSM** (7 시나리오 데이터 합쳐서 학습) — 잠재 공간이 도로/차량 동역학을 일반화하도록.
- **Policy = 시나리오별 (현행 7개 유지)** — 개별 진단 용이성 우선. Phase 6에서 Skill Library로 묶음.

### 4.1 스캐폴딩 (iter 1) ✓
- [x] `src/agent/world_model/types.py`: `RSSMConfig` Pydantic (deter_dim, stoch_dim, embed_dim, mlp_*, 손실 가중치, free_nats, sequence_length, batch_size)
- [x] `src/agent/world_model/__init__.py` 진입점
- [x] 6개 단위 테스트 (기본값, feat_dim, extra 거부, 음수 가중치 거부, 0 차원 거부, sequence_length>1)

### 4.2 데이터 수집 (iter 2) ✓
- [x] `src/agent/world_model/replay.py`:
  - `WMTrajectory` (per-episode NPZ, obs/action/reward/done + scenario_name 메타)
  - `WMReplay.from_directory(root)` 재귀 NPZ 로딩
  - `SequenceSampler(replay, sequence_length, rng)` — 시드 재현 가능 균등 샘플, 짧은 에피소드 자동 제외
- [x] `scripts/collect_wm_data.py`: 7개 시나리오의 `runs/<scenario>_curved_baseline/best_model.zip` 사용해 N 에피소드 롤아웃 → `<out-dir>/<scenario>/<idx>.npz`. 기본 stochastic predict로 다양성 확보.
- [x] 11개 새 단위 테스트 (라운드트립, 길이 mismatch 거부, 디렉터리 재귀 로딩, 짧은 에피소드 제외, sampler shape, seed 재현)
- [x] 스모크: 시나리오당 2 에피소드 = 14ep / 2265 step / 11s / ~240 step/s (FPS는 PPO predict 병목)

### 4.3 RSSM 모듈 (iter 3) ✓
- [x] `src/agent/world_model/rssm.py`:
  - `Encoder`: Dict obs (raycast 28 + ego 5 + goal 3) → 200-dim embed (concat → 2-layer MLP, SiLU)
  - `RSSMCore`: GRUCell((stoch+action) → deter), prior_net(deter→2·stoch), post_net((deter+embed)→2·stoch). std는 softplus + MIN_STD=0.1 클램프
  - `observe(action_seq, embed_seq)` (학습), `imagine(action_seq, init)` (open-loop)
  - `Decoder`: feat (h + z) → 3개 분리 헤드 (raycast/ego/goal)
  - `RewardHead`, `ContinueHead`: feat → 스칼라 (continue는 logit, BCE는 trainer에서)
  - `WorldModel`: encoder + RSSMCore + decoder + reward + continue 통합 nn.Module
- [x] 8개 단위 테스트 (Encoder/Core/Decoder/Heads shape, gradient flow on 모든 파라미터, initial_state zeros)
- [x] 학습 루프는 iter 4에서

### 4.4 학습 루프 + 손실 (iter 4) ✓
- [x] `src/agent/world_model/losses.py`: `gaussian_kl`, `kl_loss` (free_nats clip), `reconstruction_loss` (3 component MSE), `reward_loss` (MSE), `continue_loss` (BCE-with-logits, target=1-done)
- [x] `src/training/wm_config.py`: `WMTrainConfig` Pydantic (RSSM + lr/wd/grad_clip/total_steps/log/ckpt/replay/output 통합)
- [x] `src/training/train_wm.py::train_world_model(cfg)`: AdamW + grad clip + TB scalar 로깅 + 주기 체크포인트
- [x] `scripts/train_wm.py` CLI (yaml + flag override)
- [x] `configs/training/wm_default.yaml` 기본 (deter=200, stoch=30, seq=50, batch=32, total=10000, lr=1e-3)
- [x] 6개 새 손실 단위 테스트 (KL=0 일치, free_nats clamp, recon/reward/continue 동작)
- [x] **End-to-end smoke**: 21 ep 데이터 → 200 step 학습 → recon 0.82→0.04, total 7.7→1.2, ~14 steps/s on CPU. checkpoint 재로드 성공 (571k params).

### 4.5 Imagination 검증 (iter 5) ✓
- [x] `WorldModel.imagine_from(ctx_obs, ctx_actions, future_actions)` — burn-in observe + open-loop imagine, no_grad context
- [x] `scripts/eval_world_model.py`: 시나리오별 N 에피소드 샘플 → ctx_len 후 horizon step imagine → MSE vs 실제 obs/reward → log scale plot 저장
- [x] 2개 새 imagine_from 단위 테스트
- [x] **첫 학습 결과** (`runs/wm_v1`, 10k step / GPU 920s):
  - 손실 수렴: total 5.7→1.02 (KL floor=1.0), recon 0.82→0.013, reward 3.19→0.003, continue 0.71→0
  - imagination 발산 (ctx=20, horizon=30, 시나리오당 10ep):

    | scenario | recon @1 | @10 | @30 |
    |---|---:|---:|---:|
    | cruise_control | 0.038 | 0.106 | 0.110 |
    | cut_in | 0.018 | 0.044 | 0.076 |
    | lane_change | 0.034 | 0.062 | 0.060 |
    | lane_follow | 0.006 | 0.040 | 0.085 |
    | overtaking | 0.006 | 0.032 | 0.063 |
    | static_avoidance | 0.005 | 0.048 | 0.067 |
    | sudden_brake_ahead | 0.006 | 0.122 | 0.067 |
  - 대부분 시나리오는 step 10–20에서 plateau, sudden_brake_ahead는 step 10에서 가장 큰 점프 (브레이크 이벤트 반응)

### 산출물
- [x] `src/agent/world_model/` 패키지 + RSSMConfig + replay + RSSM + losses
- [x] `scripts/{collect_wm_data, train_wm, eval_world_model}.py`
- [x] 학습된 World Model 체크포인트 (`runs/wm_train/wm_v1/model.pt`)
- [x] imagination divergence plot + metrics.yaml

---

## Phase 5: Dreamer-style Joint Training (2~3주)

### 목표
World Model의 imagination rollout 안에서 Actor/Critic 학습.
실제 환경 step을 줄이고 sample efficiency 극대화.

### 아키텍처 (Phase 4 결정 연속)
- **WM = 통합 (frozen)** — Phase 4의 `runs/wm_train/wm_v1/model.pt` 그대로 사용
- **Actor + Critic = 시나리오별 (7개)** — 각 시나리오에서 independent 학습 (별도 run)

### 5.1 Actor / Critic 모듈 (iter 1) ✓
- [x] `src/agent/policy/actor_critic.py`: `ActorCriticConfig` Pydantic, `Actor` (raw Normal → tanh squash + remap throttle/brake), `Critic`
- [x] `squash_action`: steer ∈ [-1,1], throttle/brake ∈ [0,1] (DrivingEnv action box)
- [x] 10개 단위 테스트 (squash 경계, sample 그래디언트, 3D 시퀀스 입력)

### 5.2 λ-return + Dreamer 학습 루프 (iter 2) ✓
- [x] `src/agent/policy/returns.py::lambda_return` — `G_t = r_t + γc_t((1-λ)V_{t+1} + λG_{t+1})`, bootstrap=V_H
- [x] `src/training/dreamer_imagine.py::imagine_with_actor` — frozen WM의 prior dynamics에서 actor 재파라미터 샘플 H step roll
- [x] `src/training/dreamer_config.py::DreamerTrainConfig` (시나리오 검증 포함)
- [x] `src/training/train_dreamer.py::train_dreamer(cfg)`:
  - WM 로드 → freeze (`requires_grad=False` 모든 파라미터)
  - 시나리오별 replay (`<replay_dir>/<scenario>/`) → burn-in observe로 init RSSM state
  - imagine_with_actor → λ-return → actor loss `-G.mean() - entropy_coef * H` + critic loss `MSE(V, G.detach())`
  - critic 입력은 `feats.detach()`로 actor/critic 그래디언트 분리
  - AdamW × 2, grad clip, TB 로깅, 체크포인트
- [x] `scripts/train_dreamer.py` CLI + `configs/training/dreamer_default.yaml`
- [x] 9개 새 단위 테스트 (lambda_return analytical 케이스 4종, imagine 형태/가드/그래디언트)
- [x] **End-to-end smoke**: lane_follow 100 step, actor loss -9.6→-11.7, imagined reward 1.66→1.83, ~33 step/s on CPU. checkpoint 재로드 확인 (174k actor+critic params).

### 5.3 시나리오별 학습 + PPO 비교 (iter 3) ✓ (실패 원인 진단)
- [x] **WM v2** scale-up: deter=400/stoch=64/hidden=400/layers=3 → **3.4M params** (v1 571k의 6배). 10k step / GPU 16분. recon 0.83→0.021, 그 외 v1과 거의 동일.
- [x] 7개 시나리오 dreamer 5k step 학습 + 평가 (`runs/dreamer/<scenario>/actor_critic.pt` + `videos/eval-episode-{0..4}.mp4`). batch ~30분 / GPU.
- [x] **PPO 곡률 vs Dreamer 결과**:

  | scenario | PPO 곡률 | Dreamer 5k | Δ |
  |---|---:|---:|---:|
  | cruise_control | 637.1 | 14.9 | −622 |
  | lane_follow | 599.5 | 12.5 | −587 |
  | static_avoidance | 395.9 | 14.5 | −381 |
  | overtaking | 218.6 | 11.7 | −207 |
  | lane_change | 191.4 | 17.1 | −174 |
  | cut_in | 190.3 | 12.0 | −178 |
  | sudden_brake_ahead | 135.4 | 13.0 | −122 |

- **진단**: Dreamer 정책이 PPO보다 10–50배 낮음. 핵심 원인:
  1. **Imagination horizon=15 << 에피소드 100~300 step**: actor가 arrival(+10)/collision(−10) 같은 sparse 큰 보상을 imagination 안에서 보지 못함. r_hat이 +2 부근(per-step 속도/차선 보상)에서 saturate.
  2. WM의 reward MSE는 0.003로 작지만, drift된 imagination 안에서 actor가 누적하는 λ-return이 real env의 reward 분포와 어긋남.
  3. eval_seconds 평균 1.3s / 5ep = 에피소드당 0.26s ≈ 30~50 step에서 조기 종료 (collision/off-road) 추정 — actor가 imagination에서는 좋아 보이는 행동이 real env에서 안전하지 않음.
- **다음 단계 후보**: H를 50~100으로 키우거나, λ-return을 PPO 누적 reward 분포와 매칭되게 normalize, 또는 free_nats 낮춰서 latent z 활용도 강제.

### 5.4 Termination-aware 재학습 (iter 4) ✓
**진단**: 첫 Dreamer 학습이 9–17 step에서 100% off-road로 종료 = 사실상 학습 실패. 원인은 (a) replay에 done=True step이 0.34%밖에 없어서 WM의 continue head가 "항상 continue=1"로 collapse, (b) 결과 imagination에서 actor가 termination 신호를 못 받음.

**수정**:
- [x] `collect_wm_data.py --random-actions`: 시나리오당 random 정책 50ep 추가 → done_step 0.34% → 0.63%, with-done 에피소드 58% → 70%
- [x] `continue_loss(done_weight=...)`: terminal step에 100배 가중치 (class-balanced BCE)
- [x] `RSSMConfig.continue_done_weight: 100.0`
- [x] WM v3 재학습 (10k step, 1101s/GPU). WM 검증: 긴 에피소드 terminal P(done)=0.99 (이전 ~0)
- [x] Dreamer 7 시나리오 재학습 (5k step × 7, GPU) → 결과:

  | scenario | PPO 곡률 | Dreamer v1 (망가짐) | Dreamer v3 | episode 길이 변화 | PPO 대비 비율 |
  |---|---:|---:|---:|---|---:|
  | cruise_control | 637 | 14.9 | **127.4** | 9 → 58 step | 0.20× |
  | lane_follow | 600 | 12.5 | **159.5** | 11 → 82 step | 0.27× |
  | static_avoidance | 396 | 14.5 | **118.7** | 11 → 66 step | 0.30× |
  | overtaking | 219 | 11.7 | **65.3** | 11 → 41 step | 0.30× |
  | cut_in | 190 | 12.0 | **49.1** | 10 → 33 step | 0.26× |
  | sudden_brake_ahead | 135 | 13.0 | **48.1** | 9 → 28 step | 0.36× |
  | lane_change | 191 | 17.1 | **37.8** | 16 → 27 step | 0.20× |

- **에피소드 길이 3–7배 증가, reward 3–13배 증가** — 이제 Dreamer가 실제로 학습됨. 여전히 모든 에피소드가 off_road/collision으로 종료 (max_steps 도달 0회)이라 PPO 수준에는 못 미치지만, 비정상 → 정상 범위로 진입.
- [x] `DrivingEnv.metadata["render_fps"] = 10` (policy_frequency 매칭) → 비디오가 실시간으로 재생됨

### 5.5 H=50 ablation (iter 5) ✓
같은 데이터/WM v3 위에서 **imagination_horizon만 15 → 50** 변경. 7시나리오 × 5k step on GPU, 6.3 step/s × ~750s/시나리오 = 약 88분.

| scenario | PPO | Dreamer H=15 | Dreamer H=50 | H=50 vs H=15 | episode 길이 (H=50) |
|---|---:|---:|---:|---:|---|
| cruise_control | 637 | 127.4 | 114.1 | −10% | 52 step |
| lane_follow | 600 | 159.5 | 111.8 | −30% | 61 step |
| static_avoidance | 396 | 118.7 | 68.5 | −42% | 44 step |
| overtaking | 219 | 65.3 | 63.3 | −3% | 42 step |
| cut_in | 190 | 49.1 | **66.7** | **+36%** | 40 step |
| sudden_brake_ahead | 135 | 48.1 | **66.2** | **+38%** | 37 step |
| lane_change | 191 | 37.8 | **62.7** | **+66%** | 42 step |

- **H 늘리기는 시나리오 의존적**: 동적 상호작용/반응형 시나리오(cut_in, sudden_brake_ahead, lane_change)는 +36~66% 향상; 단순 주행(cruise, follow, static)은 오히려 −10~42% 하락.
- 가설: 단순 주행은 short-horizon만 봐도 잘 풀리는데, H=50으로 늘리면 WM의 imagination drift가 누적되어 actor를 misled.
- 모든 시나리오 여전히 off_road/collision 종료 (max_steps 도달 0번) — 정책이 도로 위에 *안정적으로* 머무는 데는 추가 작업 필요.
- std_reward 큼 (cruise/follow는 18~192 분포로 큰 변동) — 일부 시드에서는 잘 가다가 다른 시드에서 빨리 종료. 곡률 무작위화에 따른 정책 강건성 부족.

### 5.6 WM imagination 발산 분석 + 시나리오별 best-H 합성 (iter 6) ✓
- **WM v3 발산 측정** (`scripts/eval_world_model.py --horizon 50`):
  - recon MSE @1 → @50 비율: cut_in 0.86× (감소!), cruise 1.8×, lane_change 1.7×, lane_follow 4×, overtaking 5.4×, static 11×, sudden_brake **15×** (가장 큼)
  - 발산 비율과 H=50 효과가 깔끔하게 상관관계는 아님: sudden_brake_ahead는 가장 발산하지만 H=50에서 +38% — sparse trigger event에서는 imperfect WM이라도 "뭔가 곧 일어남" 신호만으로 도움.
- **시나리오별 best-H 선택** (추가 학습 없이 두 batch에서 합성):

  | scenario | best H | Dreamer | std | PPO 곡률 | gap |
  |---|---|---:|---:|---:|---:|
  | cruise_control | H=15 | 127.42 | 54.1 | 637.08 | 5.0× |
  | lane_follow | H=15 | 159.51 | 88.4 | 599.49 | 3.8× |
  | static_avoidance | H=15 | 118.70 | 58.1 | 395.88 | 3.3× |
  | overtaking | H=15 | 65.28 | 18.1 | 218.64 | 3.3× |
  | cut_in | **H=50** | 66.69 | 10.7 | 190.31 | 2.9× |
  | lane_change | **H=50** | 62.74 | 15.1 | 191.37 | 3.1× |
  | sudden_brake_ahead | **H=50** | 66.23 | 13.2 | 135.37 | 2.0× |
  | **AVG** | mixed | **95.22** | — | 338.30 | **3.6×** |

- best-H 합성으로 **평균 PPO 격차 3.6배**까지 좁힘. 시나리오별 H 선택이 의미 있는 일반화: 단순 주행은 short, 반응형/동적은 long.

### 5.7 perception 확장 — `lane_sense` 5-dim (iter 7) ✓
사용자 지적: raycast는 차선 마킹(점선)을 못 봄(physical 아님). 현실 LDW가 사용하는 신호를 별도 obs 키로 모델링.

- [x] 새 obs 키 `lane_sense (5,)`:
  - `dist_left_marking`, `dist_right_marking` (camera-style 상대 신호)
  - `heading_vs_lane`, `local_curvature` (camera-style 상대 신호)
  - `lane_index_norm` (HD-map / GPS-style 절대 신호)
- [x] `World.centerline_curvature(x)` 추가 — sin centerline의 분석적 κ
- [x] `sensors.py::lane_sense_vector` + 9 단위 테스트 (centered/leftmost/rightmost/single-lane/heading wrap/curvature sign+clip/offset shift)
- [x] **end-to-end 통합**: DrivingEnv obs space 4-key, RSSMConfig (`obs_lane_sense_dim=5`, `obs_total_dim 36→41`), Encoder concat, Decoder 4-head, replay schema (`obs_lane_sense` 컬럼), train_wm/train_dreamer/dreamer_evaluate/eval_world_model 모두 lane_sense 처리
- [x] **현실 비유 정합성**: 4 obs 키가 자율주행차 센서 모달리티와 1:1 — raycast↔LIDAR/radar, ego_state↔IMU, goal_relative↔GPS+goal, lane_sense↔front camera+HD map
- [x] 222 테스트 통과 (기존 213 + 9 new lane_sense), ruff/mypy clean
- **호환성**: 기존 `runs/wm_data/`, `runs/wm_train/wm_v3/`, `runs/dreamer/` 모두 4-key obs 미반영이라 그대로 못 씀. Phase 6 진입하든 ITS Stage A로 가든, 진행 시점에 데이터/WM 재수집·재학습 필요.

### 산출물
- [x] Actor/Critic 모듈 + λ-return + 학습 스크립트
- [x] 시나리오별 7개 Dreamer 정책 체크포인트 (`runs/dreamer/<scenario>/`)
- [x] 평가 비디오 35개 (5 ep × 7 시나리오)
- [x] `runs/dreamer/batch_summary_dreamer.yaml` — PPO와 직접 비교 가능한 형태

---

## Phase 6: Skill Library 구축 + Skill Selector (2주)

### 목표
각 스킬을 독립 학습된 모듈로 만들고, 상황에 맞는 스킬을 선택하는 메타 컨트롤러 추가.

### 6.1 스킬 모듈 (`src/agent/skills/`) ✓
- [x] `base.py::Skill` 추상 클래스 (`can_activate`, `is_complete`, `act`, `reset`) + `SkillContext` dataclass + `PolicyAgent` Protocol
- [x] `base.py::ScenarioSkill`: 학습된 정책을 PolicyAgent로 받아 단일 스킬로 래핑
- [x] `ppo_agent.py::PPOPolicyAgent`: SB3 PPO checkpoint를 PolicyAgent로 어댑트 (deterministic 기본). Dreamer는 기존 `DreamerPolicyAgent`가 protocol을 이미 만족.
- [x] `library.py::SkillLibrary`: insertion-ordered 레지스트리 (register/get/names/reset_all)
- [x] `runner.py::SkillRunner`: 매 step selector 호출 → 활성 스킬 변경 시 reset → action forward. step counter + handoff 추적.

### 6.2 Skill Selector ✓ (Phase 6.A)
- [x] `selector.py::RuleBasedSelector`: 4-key obs 기반 우선순위 cascade — sudden_brake → cut_in → static_avoidance → lane_change → overtaking → cruise_control / lane_follow
- [x] 임계값은 모두 hyperparameter (front_close_norm, side_close_norm, slow_speed_norm, goal_lateral_threshold, cruise_speed_norm)
- [ ] **Phase 6.B**: 학습 기반 (메타 RL, options framework) — 후속

### 6.3 통합 + 검증 ✓ (단위 수준)
- [x] 18개 단위 테스트: PolicyAgent protocol, ScenarioSkill 위임, library register/get/duplicate, RuleBasedSelector 7가지 분기, SkillRunner 핸드오프
- [ ] 통합 시나리오 (출발 → 차선변경 → 추월 → 도착) — Phase 7 ITS 라우팅 합쳐서 실행
- [ ] 종단간 성공률 측정 — 정책 재학습 후

### 6.4 호환성 메모
**기존 정책 체크포인트는 lane_sense (5-dim, 5.7) 추가 전이라 obs space 불일치로 그대로 못 씀**. Phase 7 ITS 환경 + 4-key obs로 데이터 재수집 + 정책 재학습 후 SkillLibrary에 채워 넣으면 통합 시나리오 (6.3) 실행 가능.

---

## Phase 7: 실제 도로 데이터 통합 — ITS Sejong (신규, 2~3주)

### 목표
synthetic 곡선 도로(sin curvature) → 실제 한국 도로 geometry로 환경 격상. 출발지/목적지 지정 → A* on 노드-링크 그래프 → 해당 경로만 시뮬레이션.

### 7.1 ITS 데이터 로드 (`src/env/road_network/`)
- [ ] `loaders.py`: geopandas로 `data/NODELINKDATA_*/MOCT_LINK.shp`, `MOCT_NODE.shp`, `TURNINFO.dbf`, `MULTILINK.dbf` 파싱
- [ ] EPSG:5179 (Korea TM) → local meter origin 평행이동 (bbox 중심점 기준)
- [ ] **세종시 4동 권역 bbox**: 집현동 + 해밀동 + 소담동 + 아름동 포함되는 사각형 구획 (사용자 결정, memory: `its_sejong.md`)
- [ ] `network.py::RoadNetwork` 자료구조 (nodes dict + links dict + 인접 인덱스) + npz 캐시

### 7.2 Polyline 도로 + 라우팅
- [ ] `RealRoadConfig`: 기존 `RoadConfig`(sin curvature)와 평행한 polyline-기반 도로. `World`가 polyline에서 `centerline_offset/tangent/curvature` 제공
- [ ] `routing.py::astar(network, start_id, goal_id) -> Route`: Heuristic = 유클리드 거리. TURNINFO 위반 시 무한 비용
- [ ] `Route` = ordered list of links → ego가 따라야 할 polyline (concatenation + 부드러운 연결)

### 7.3 Sim 통합
- [ ] `DrivingEnv`가 (시나리오 OR Route) 둘 다 받게 통합. Route 모드는 시작/도착 노드를 받고 polyline 기반 World 구성
- [ ] 양방향 도로 + 중앙분리대 (Phase 7 후반): `Road.direction` + median polygon. lane_sense에 `side_of_road` dim 추가 검토

### 7.4 재학습 + Phase 6 통합
- [ ] Phase 7 환경에서 새 4-key 데이터 수집 → WM v4 → 시나리오별 정책 (PPO 또는 Dreamer)
- [ ] SkillLibrary 채우기 + 다중 스킬 ITS 라우트 통합 평가

### 산출물
- [ ] 세종시 4동 권역 polyline 네트워크 캐시
- [ ] A* 라우팅 + 통합 시나리오 평가
- [ ] 새 4-key obs 정책 (스킬 라이브러리 채워짐)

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

## Phase 8: report §9 우선순위 대응 (2026-05-10 ~ 05-11)

`report/PROJECT_LEVEL_ASSESSMENT.md` (2026-05-10) 의 §6 약점 / §9 우선순위에 직접 대응. 시간순:

### 8.2 v1 — Speed limit fixed penalty (`runs/09_phase8_speed_limit/`)
- [x] `PPOConfig.speed_limit_mps`, `RewardWeights.speed_limit`, `DrivingEnv` speed_violation flag, eval_sejong_route speed_violation_pct
- [x] **abandoned** — arrival 72→38% disaster. Root cause: obs 가 한계를 모름

### 8.1 — DreamerV3 minimal upgrade (`runs/10_phase8_dreamerv3/`)
- [x] symlog reward / symexp / `symlog_reward_loss`
- [x] balanced KL α-balancing (`balanced_kl_loss`, `balanced_categorical_kl_loss`)
- [x] Categorical latent 32×32 one-hot + straight-through 샘플링
- [x] 31 unit/integration tests (DreamerV3 stack)
- [x] **wash** — V3 ≈ V2 imagination MSE tie (0.066). `kl_alpha` default 0.8→0.2 bug fix (paper β_rep/β_dyn 1:5 ratio)
- [x] Toggles preserved (`use_discrete_latent`, `use_balanced_kl`, `use_symlog_reward`) for future pixel-obs phases

### 8.3 — NuPlan-style CLS metric (`runs/11_phase8_cls_metric/`)
- [x] `src/training/cls_metric.py::CLSCollector` (RC + infraction + TTC + comfort)
- [x] `cls_routing_quality` (speed_violation 제외 — 모든 모델이 학습 안 했을 때 비교용)
- [x] 11 unit tests
- [x] `eval_sejong_route.py` 자동 wiring
- [x] Backfill 4개 baseline → arrival 가 못 보던 8× safety gap 노출

### 8.2-v2 — Obs-aware speed limit (`runs/12_phase8_speed_limit_v2/`) ★ DEPLOYMENT WINNER
- [x] `ego_state` 5→6 dim: `speed_limit_norm` channel
- [x] `ScenarioConfig.speed_limit_range` + per-reset random sampling
- [x] iter 1: obs channel only → arrival 25→31%, speed_viol 62→51% (partial)
- [x] iter 2 (user 지적 root cause): `start_speed_from_limit` (per-reset `start.v = U(0.3, 0.7) × limit`) + range `(5, 15)` + speed reward clip at limit → arrival **75%**, CLS score **0.432**
- [x] iter 3 (narrow_road tune): range `(3, 13)` + penalty -1.5 → speed_viol **21.6%**, CLS score **0.462**
- [x] vs Phase 6.B v2 (prior arrival 75% best): same arrival, **11× safer ttc, 38× higher CLS score**
- [x] Deployment ckpts: `runs/12_phase8_speed_limit_v2/<scenario>_v2_iter3/best_model.zip`

### 8.4 — BC pretraining + RL fine-tune (deferred)
- [ ] `scripts/play_human.py` 로 user 가 직접 demo 수집 필요 (autonomous 불가)
- [ ] `collect_bc_data.py`, `train_bc.py`, `train_ppo.py --init-from` (인프라 신규)

### Phase 8 종합

| Phase | 결과 | 영향 |
|---|---|---|
| 8.1 DreamerV3 | wash | Toggles preserved, kl_alpha default 0.2 로 수정 |
| 8.2 v1 (fixed) | abandoned | obs missing 진단 → v2 의 길 열어줌 |
| 8.2-v2 | **dominating** | arrival 25→75%, CLS 0.064→0.462 (7.2×) |
| 8.3 CLS | infra success | NuPlan-grade 비교 가능 |

---

## Phase 10: 실주행 로그 기반 교정 (출처: `real_AV`, 2026-12-21)

세종 테스트베드 실제 자율주행 버스 로그(814초, RTK·IMU·CAN·LiDAR·V2X) 분석 결과를 옵트인(기본값 변경 없음)으로 반영. 실주행 원본 데이터는 비공개이며 집계 수치·파생 파라미터만 기록한다.

### 근거 사실 (F1~F5, source: `real_AV`, 2026-12-21)
- **F1 (차량 운동학)**: Kinematic Bicycle Model이 실차 yaw rate를 `R² = 0.988`로 설명하나, ① 조향 명령→yaw 응답 **0.20 s 지연**(액추에이터 추종 지연 0.10 s 별도), ② 저속 이득 `0.865` 및 **언더스티어 구배 `K_us ≈ 0.012 s²/m`** (`L_eff = L + K_us·v²`), ③ 축거·조향비는 곱(`L·ratio ≈ 89 m`)으로만 식별됨.
- **F2 (안전 필터)**: 정지 가정 `TTC = d/v`는 선행차 4~5 m 추종 구간(이동 프레임 4.3%)에서 `TTC < 2 s`를 `48.6%`로 과잉 판정. 거리 시간 변화율(상대속도) 반영 시 `4.3%`로 하락.
- **F3 (센서 모델)**: 28빔 ADAS 프리셋을 실 LiDAR에 에뮬레이션하면 전방 150 m 적중률 `83%`, 측면 60 m `87~98%`, 후방 50 m `93%`로 경계 벽 4개뿐인 직선 도로와 분포가 다름.
- **F4 (월드모델)**: 실로그 11k 샘플로 `(상태 31 + 행동 2) → Δ상태` 자유형 MLP(256×256) 학습 시 5 s 롤아웃 속도 MAE `0.67 m/s` (persistence `0.49`보다 나쁘고 3-파라미터 물리 모델 `0.17` 대비 크게 열세).
- **F5 (추적 객체)**: 실차 추적기는 객체 중심, LiDAR는 근접면을 관측(7.7 m 버스 기준 4~5 m 오프셋). 60 m 밖 타깃은 V2X·지도 출처.

### P1 — `vehicle.py` 조향 지연 큐 + 언더스티어 항 ✅ (2026-12-21)
- [x] `VehicleParams`: `steer_delay_s=0.0`, `understeer_k=0.0`, `steer_ratio=None` 추가 (옵트인, 기존 회귀 없음)
- [x] `kinematic_bicycle_step(..., effective_delta=None)` 순수 함수 유지 + `L_eff = L + understeer_k·v²`
- [x] `Vehicle`: 길이 `round(steer_delay_s/dt)` 지연 큐(정확히 $z^{-N}$ 지연; post-step `delta` 적재)
- [x] `configs/vehicle/bus_sejong.yaml` 추가 (`L=4.1`, `ratio=21.7`, `delay=0.2`, `K_us=0.012`, `7.71×2.04 m`)
- [x] 검증: `tests/env/test_vehicle_real_av.py` 4/4 + 전체 `pytest` 통과 (`327 passed`)

### P2 — `safety_shield.py` 상대속도 기반 TTC + 히스테리시스 + rate limiter ✅ (2026-12-21)
- [x] `SafetyShieldConfig.mode: "static" | "relative" = "static"` (옵트인)
- [x] `relative`: `d_front` 시간 미분(EMA) 기반 `closing_speed`, 분리 시 `TTC = ∞`, 진입 `2.0 s` / 해제 `2.5 s` 히스테리시스, 브레이크 변화율 제한(`max_brake_rate_per_s=3.0`)
- [x] `eval_sejong_route.py --shield-mode {static,relative}` 및 에피소드별 `reset()` 연결
- [x] 검증 (`tests/agent/skills/test_safety_shield.py` 7/7) 및 세종 32링크 실측 비교 (`Phase 8.2-v2 iter 3`, 재학습 없음):

| 지표 | No Shield (`iter 3`) | `static` shield | **`relative` shield (P2)** |
|---|---:|---:|---:|
| 도착률 | 24/32 (75.0%) | 26/32 (81.2%) | **26/32 (81.2%)** |
| 충돌 / 이탈 | 7 / 1 | 5 / 1 | **5 / 1** |
| 속도위반 스텝 | 21.6% | 12.1% | 12.8% |
| `ttc_p10` 평균 | 4.61 s | 5.60 s | 5.28 s |
| **`jerk_rms` 평균** | 2.84 m/s³ | 15.61 m/s³ | **12.62 m/s³ (-19.2% vs static)** |
| `CLS score` | 0.462 | 0.506 | 0.468 |

> 참고: `relative` 모드는 `jerk_rms`를 `static` 대비 `19.2%` 낮추고 동일한 도착률/충돌 감소를 유지했다. `CLS`가 `0.506 → 0.468`로 소폭 낮아진 이유는 `cls_metric.py`가 아직 정지 가정 TTC로 감점하기 때문이다(F2와 동일한 현상). 후속으로 `CLSCollector`에도 상대속도 TTC 옵션을 검토할 수 있다.

### P3 — `world.py` 도로변 정적 구조물 옵션 ✅ (2026-12-21)
- [x] `RoadConfig.roadside_clutter_density: float = 0.0` (옵트인, 차로 바깥 1~3 m 양측 곡률 추종 소형 장애물)
- [x] `self._clutter_polys`를 `collision_polygons()`(raycast)에만 포함시켜 차로 내 충돌 로직과 분리
- [x] 밀도별 28빔 평균 적중률 실측 (`include_road_boundary=False`, 10회 평균): `0.00 → 0.0%`, `0.15 → 37.1%`, `0.25 → 50.4%`, `0.35 → 61.8%`, `0.50 → 68.6%`, `0.80 → 76.8%`, **`1.00 → 81.4%`** (실도로 ≥80% 충족)
- [x] 검증: `tests/env/test_world_clutter.py` 통과

### P4 — `rssm.py` 물리 사전구조 ✅ (2026-12-21)
- [x] `RSSMConfig`: `physics_prior: bool = False` 및 역정규화·물리 파라미터(`physics_dt`, `physics_wheelbase`, `physics_understeer_k`, `physics_max_speed` 등) 추가 (옵트인)
- [x] `bicycle_prior_step()`: 정규화 `ego_state`의 `(v, sinθ, cosθ, δ)`를 미분 가능 PyTorch bicycle 스텝으로 예측, `WorldModel.forward` 및 `imagine_from`에서 디코더는 잔차(Δego)만 학습
- [x] 검증: `tests/agent/world_model/test_physics_prior.py` 2/2 통과 (해석적 가속 + open-loop 롤아웃 일치)

### P5 — `scripts/eval_offline_real.py` 오프라인 정책 실증 ✅ (2026-12-21)
- [x] 비공개 `lidar_features.parquet` + 20 Hz 제어 명령 CSV를 CLI 인자로 수신해 병합(원본 데이터 저장소 미포함)
- [x] `configs/vehicle/bus_sejong.yaml` 기반 정규화, 임시 goal(`goal_relative=[20/100, 0, 0]`, 리포트 명시), `a_delta` vs `Δswa_can`, 1 s 적분 `swa` MAE/`r`, 종방향 `ax` `r`/MAE(전체·이동 구간), `TTCSafetyShield` 개입률 마크다운 리포트 및 산점도 출력
- [x] 검증: `tests/training/test_eval_offline_real.py` 2/2 통과 (전체 `pytest` **`334 passed`**)
- [x] **실주행 16,123 프레임 실측 요약** (`scripts/run_offline_real_batch.py`, `Phase 8.2-v2 iter 3` × 7 + `SkillRunner` × `{static, relative}`):
  - **안전 필터 개입률**: `static` **`41.7%`** → `relative` **`6.7%`** (6.2× 감소; `real_AV` 기대값 `48.6%` / `4.3%`와 정합).
  - **종방향 `ax` MAE (이동 구간 >1 m/s)**: `relative` 적용 시 전 정책 **49~57% 개선** (예: `lane_change` `1.008 → 0.432`, `static_avoidance` `1.012 → 0.436`, `lane_follow` `1.042 → 0.535 m/s²`).
  - **조향 일치도**: **`static_avoidance` 유일 양의 상관** (적분 `swa` `r=+0.461`, MAE `27.48°`); 타 정책은 밀집 LiDAR 분포 괴리로 `r=-0.25~-0.34`. `Δswa` 부호 일치율은 `0.500~0.532` (`goal`/`lane_sense` 결손 + open-loop 한계).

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
| 7. ITS Sejong + 평가 | 1주 | 14주 |
| 8. report §9 대응 (8.1/8.2/8.3) | 2일 (2026-05-10/11) | 14주 + 2일 |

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
