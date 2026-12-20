# CLAUDE.md — Claude Code 작업 컨텍스트

> 이 파일은 Claude Code가 본 프로젝트에서 작업할 때 따라야 할
> **컨벤션, 우선순위, 주의사항**을 정의합니다.
> 반드시 작업 시작 전에 본 파일을 읽어주세요.

---

## 1. 프로젝트 한눈에

- **목적**: 2D 환경에서 자율주행 RL 에이전트 학습 (World Model 내장)
- **Plan은 외주(A* 등), 학습은 Skill + Control 계층에 집중**
- **현재 Phase**: 8.2-v2 iter 3 완료 (2026-05-11). Phase 8 (DreamerV3 wash + obs-aware speed limit dominating + CLS metric) 종결. 다음 후보: Phase 8.4 BC (user keyboard 필요) / Phase 9+ (multi-agent / safe RL).
- **상세**: `README.md`, `ARCHITECTURE.md`, `PLAN.md` 참조

---

## 2. 작업 시작 전 체크리스트

새로운 작업 시작 시 다음을 확인:

1. **현재 Phase 확인**: `PLAN.md`의 어느 Phase 작업 중인지 명확히
2. **관련 모듈의 기존 코드 검토**: 중복 구현 방지
3. **인터페이스 호환성 확인**: `ARCHITECTURE.md` §5 참조
4. **테스트 커버리지 확인**: 기존 테스트가 깨지지 않게

---

## 3. 코딩 컨벤션

### 3.1 Python 스타일
- **Python 3.10+ 문법 사용** (`list[int]`, `X | None` 등)
- **타입 힌트 필수** (모든 함수 시그니처, 클래스 속성)
- **Docstring**: Google 스타일
- **Formatter**: `ruff format` (line length 100)
- **Linter**: `ruff check`

### 3.2 명명 규칙
- 클래스: `PascalCase` (예: `BicycleVehicle`, `RaycastSensor`)
- 함수/변수: `snake_case`
- 상수: `UPPER_SNAKE_CASE`
- 사적 멤버: `_leading_underscore`
- 환경 ID: `kebab-case` (예: `lane-follow-v0`)

### 3.3 데이터 클래스
- **무조건 Pydantic v2 사용** (`BaseModel`)
- 설정/구성 객체는 모두 Pydantic
- 가벼운 내부 컨테이너만 `dataclass` 허용

### 3.4 모듈 구조
```python
"""Module docstring: 한 줄 요약."""
from __future__ import annotations

# 표준 라이브러리
import math
from pathlib import Path

# 서드파티
import numpy as np
import torch

# 로컬
from src.env.types import Pose, VehicleState

# === Constants ===
DEFAULT_WHEELBASE = 2.5

# === Classes ===
...

# === Functions ===
...
```

---

## 4. 폴더 구조 (변경 시 주의!)

```
src/
├── env/                # 시뮬레이션 환경 (수동 작성)
│   ├── vehicle.py      # ⚠️ Bicycle model — 변경 시 단위 테스트 필수
│   ├── world.py        # 도로/장애물
│   ├── sensors.py      # raycast
│   ├── scenarios/      # 시나리오별 환경 정의
│   ├── types.py        # Pydantic 모델 (Pose, Action 등)
│   └── gym_env.py      # ⚠️ Gym 인터페이스 — 변경 시 영향 큼
├── planner/            # A* 등 (학습 X)
├── agent/
│   ├── world_model/    # RSSM (Phase 4+)
│   ├── policy/         # PPO/SAC 래핑
│   └── skills/         # 스킬 모듈 (Phase 6+)
├── training/           # 학습 루프
└── visualization/      # pygame 렌더링
```

**규칙**:
- `env/` 내부 모듈끼리는 의존 가능, 외부 의존은 `numpy`, `shapely`, `pydantic`만
- `agent/`는 `env/types.py`만 참조 (구체 환경에 의존 금지)
- `training/`은 `env/`, `agent/`, `configs/` 참조 가능

---

## 5. 절대 하지 말아야 할 것

### 5.1 Plan Layer를 학습으로 풀지 말 것
- A*, Dijkstra, RRT 등 고전 알고리즘은 **그대로 사용**
- 학습 기반 path planner 구현 금지 (별도 합의 없이는)

### 5.2 Pixel-based observation을 디폴트로 만들지 말 것
- 1인칭 시점은 **raycast로 구현** (CNN 기반 픽셀 입력은 옵션)
- Pixel observation은 명시적으로 요청된 경우에만

### 5.3 환경에 학습 코드 의존성 추가 금지
- `src/env/`는 PyTorch, Stable-Baselines3 등에 의존하지 말 것
- 환경은 **순수 numpy + shapely + pydantic**으로만 구성

### 5.4 외부 환경에 강결합 금지
- `highway-env`는 Phase 1의 임시 베이스라인
- Phase 2 이후 자체 환경으로 교체 가능해야 함
- 학습 코드는 `gymnasium.Env` 인터페이스에만 의존

### 5.5 Reward 함수를 코드 안에 박지 말 것
- 모든 reward weight는 **YAML config에서 로드**
- 하드코딩 시 reward shaping 실험이 매우 번거로워짐

---

## 6. 권장 작업 순서

### 6.1 새 기능 추가 시
1. `ARCHITECTURE.md`에 어떻게 들어가는지 먼저 글로 적기
2. 인터페이스(타입 시그니처)부터 정의
3. 단위 테스트 먼저 작성 (`tests/`)
4. 구현
5. 통합 테스트
6. `PLAN.md` 체크박스 갱신

### 6.2 버그 수정 시
1. 재현 가능한 단위 테스트부터 작성 (실패 확인)
2. 수정
3. 테스트 통과 확인
4. 회귀 방지를 위해 테스트 유지

### 6.3 리팩토링 시
1. 기존 테스트가 모두 통과하는지 확인
2. 한 번에 한 가지만 (행동 변경 + 구조 변경 동시 금지)
3. 커밋 단위 작게 유지

---

## 7. 자주 사용하는 명령어

```powershell
# 가상환경 활성화 (새 PowerShell 세션마다 1회)
.\.venv\Scripts\Activate.ps1

# 의존성 설치 (최초 1회)
pip install torch --index-url https://download.pytorch.org/whl/cu128  # GPU 휠 먼저
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .                                                       # editable install

# 테스트 실행
pytest tests/ -v
pytest tests/env/ -v --cov=src/env

# 단일 테스트 (디버깅 시 자주 사용)
pytest tests/env/test_vehicle.py -v
pytest tests/env/test_vehicle.py::test_steering_rate_limit -v

# 코드 포맷팅 + 린트
ruff format src/ tests/
ruff check src/ tests/ --fix
ruff check src/env/vehicle.py --fix       # 단일 파일

# 타입 체크
mypy src/

# 학습 실행 (Phase 1: PPO 베이스라인)
python scripts/train.py --config configs/training/ppo_lane_follow.yaml

# 학습 실행 (Phase 5+: World Model 기반 Dreamer)
python scripts/train_dreamer.py --config configs/training/dreamer_lane_follow.yaml

# 키보드로 운전 (BC 데이터 수집)
python scripts/play_human.py --scenario lane_follow

# TensorBoard
tensorboard --logdir runs/
```

---

## 8. 환경 정보 (Windows + PowerShell)

- **OS**: Windows 11
- **Shell**: PowerShell
- **Python**: 3.11.9 (가상환경 `.venv`)
- **GPU**: NVIDIA RTX 5060 Ti (Blackwell, sm_120) — **CUDA 12.8 휠 필수** (cu121 휠은 sm_90까지만 지원)
- **PyTorch 설치**: `pip install torch --index-url https://download.pytorch.org/whl/cu128` 를 `requirements.txt` 보다 먼저 실행해야 GPU 휠이 보존됨

### 8.1 Windows에서 자주 만나는 이슈
- venv 활성화 거부 시: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (최초 1회)
- 경로에 한글 포함 시 일부 라이브러리 오작동 → 영문 경로 권장
- `pygame`은 conda보다 pip 설치가 안정적
- `shapely`는 Windows wheel 자동 설치됨 (별도 GEOS 설치 불필요)
- **Long path** 활성화 필요할 수 있음 (체크포인트 경로 길어질 시)

---

## 9. 문서 관리

### 9.1 작업 후 갱신해야 하는 문서
| 변경 종류 | 갱신 대상 |
|----------|----------|
| 새 모듈 추가 | `ARCHITECTURE.md` |
| Phase 작업 진행 | `PLAN.md` 체크박스 |
| 인터페이스 변경 | `ARCHITECTURE.md` §5 |
| 새 의존성 추가 | `requirements.txt`, `pyproject.toml` |
| 새 명령어 추가 | `README.md` "빠른 시작" 섹션 |

### 9.2 Decision Log
중요한 설계 결정은 `ARCHITECTURE.md` §7 (Decision Log)에 추가:
- 무엇을 결정했는가
- 왜 결정했는가
- 어떤 대안을 고려했는가

---

## 10. Claude에게 (메타 가이드)

- **사용자(IJ)는 한국어로 대화**합니다. 코드 주석/docstring은 영문 가능, 설명/대화는 한국어.
- **사용자는 구체적 숫자와 사양을 선호**합니다. "빠르다", "효율적이다" 같은 모호한 표현 대신 "300 FPS", "5MB 메모리" 식으로.
- **사용자는 논리적 일관성을 적극적으로 검증**합니다. 가정과 결론이 맞물리는지 명확히.
- **추측보다 확인**: 모르는 부분은 묻거나, 작은 실험 코드로 확인 후 진행.
- **단계적 진행**: 큰 작업도 작은 단위로 쪼개서, 각 단위마다 사용자 확인.

---

## 11. 빠른 참조 — 주요 인터페이스

### Action
```python
# action: np.ndarray, shape=(3,), dtype=float32
# [0] 조향 각가속도: [-1, +1]
# [1] 엑셀:         [0, 1]
# [2] 브레이크:      [0, 1]
```

### Observation (raycast 기반, Phase 8.2-v2 이후)
```python
{
    "raycast": np.ndarray,       # shape=(28,), 정규화된 거리 (ADAS suite 기본)
    "ego_state": np.ndarray,     # shape=(6,) [v_norm, sin_θ, cos_θ, δ_norm,
                                  #            lane_offset_norm, speed_limit_norm]
    "goal_relative": np.ndarray, # shape=(3,) [Δx_norm, Δy_norm, Δθ_norm]
    "lane_sense": np.ndarray,    # shape=(5,) [dist_left, dist_right,
                                  #            heading_vs_lane, curvature, lane_idx_norm]
}
```
**주의**: Phase 6/7 ckpts (5-dim ego_state, no `speed_limit_norm`) 은 현재 env 에 load 불가. 
Phase 8.2-v2 iter 3 ckpts (`runs/12_phase8_speed_limit_v2/<scenario>_v2_iter3/`) 가 최신 deployment default.

### Vehicle State (내부)
```python
class VehicleState(BaseModel):
    x: float          # m
    y: float          # m
    theta: float      # rad
    v: float          # m/s
    delta: float      # rad (조향각)
```
