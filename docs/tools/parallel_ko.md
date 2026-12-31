# 병렬 시뮬레이션 스윕

SimTCAD에서는 서로 독립적인 파라미터 조건이나 여러 개의 전체 바이어스 곡선을 여러 프로세스에서 동시에 계산할 수 있어요.
기본값은 지금처럼 작업자 하나로 순서대로 실행하는 방식이에요.

## 명령어와 TOML 설정

```bash
simtcad run decks/pn_diode_2d.toml -o results --jobs 4
```

SimTCAD 명령어를 제공하는 설치 환경에서는 `simtcad` 대신 `simtcad`를 사용할 수 있어요.
덱 파일에 설정을 저장하려면 별도의 섹션을 추가하세요.

```toml
[parallel]
jobs = 4
threads_per_worker = 1
```

이 설정은 TOML의 `[sweep]`에서 만들어지는 독립적인 조합에 적용돼요.
명령어로 지정한 값이 덱 설정보다 우선하고, `--jobs 1`을 주면 순서대로 실행해요.
`--threads-per-worker N`으로 각 작업자가 쓰는 스레드 수도 바꿀 수 있어요.

작업자마다 `n000_iv.csv`처럼 자기 노드의 파일에 결과를 써요.
어느 작업자가 먼저 끝나든 `manifest.json`에는 원래 스윕 순서대로 결과가 기록돼요.

기본 `.otd` 덱 하나는 시뮬레이션 하나이므로 하나의 노드로 실행돼요.
여러 `.otd` 덱을 동시에 돌리려면 Python의 `run_parallel`을 쓰고, 덱마다 출력 폴더를 따로 지정하세요.

## 스레드 수

작업자를 시작하기 전에 `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `RAYON_NUM_THREADS`를 작업자당 스레드 수로 설정해요.
기본값은 1이에요. 여러 시뮬레이션이 동시에 돌아가면서 각자 모든 CPU 코어를 쓰려고 경쟁하는 일을 막기 위해서예요.
실행이 끝나면 부모 프로세스의 환경 변수는 원래대로 돌아가요.

작업자 수와 작업자당 스레드 수를 곱한 값이 사용 가능한 CPU 코어 수를 넘지 않도록 정하는 것이 좋아요.
작업자는 새 프로세스로 시작하므로 Windows, Linux, macOS에서 같은 방식으로 동작해요.

## Python API

```python
from simtcad.flow import run_deck_file

result = run_deck_file("decks/mosfet_2d.toml", output_root="results", jobs=4)
```

설계 API로 소자를 만드는 스크립트에서도 아래 함수를 사용할 수 있어요.

```python
import numpy as np
from simtcad.constants import MaterialParams
from simtcad.device.solver2d import DeviceSolver2D
from simtcad.geom.mesh2d import build_pn_diode_2d
from simtcad.parallel import run_parallel


def simulate(na):
    # Create the device inside the worker process.
    mesh = build_pn_diode_2d(Na=na, nx_half=20, ny=3)
    solver = DeviceSolver2D(mesh, MaterialParams())
    solver.solve_equilibrium()
    states = solver.sweep_bias("anode", np.linspace(0.0, 0.6, 7))
    return [float(s.currents["anode"]) for s in states]


if __name__ == "__main__":
    curves = run_parallel(simulate, [1e16, 2e16, 4e16, 8e16], jobs=2, threads_per_worker=1)
```

함수와 입력, 반환값은 프로세스 사이에 전달할 수 있어야 해요(pickle 지원).
함수는 모듈 최상위에 정의하고, 호출부는 `if __name__ == "__main__":` 아래에 두세요.
결과는 입력과 같은 순서로 돌아와요.
설계 API를 쓸 때는 이런 함수에 파라미터만 전달하고, 함수 안에서 구조를 만들면 돼요.
작업자 안에서 다시 병렬 스윕을 실행하면 프로세스가 너무 많아지므로 피하는 것이 좋아요.

## 여러 곡선으로 나누기

하나의 연속 바이어스 스윕에서는 각 점이 이전 바이어스의 해를 초기값으로 사용해요.
따라서 **한 곡선 안의 바이어스 점은 순서대로** 계산해요.
서로 다른 곡선은 각각 평형 상태부터 시작하므로 병렬로 계산할 수 있어요.

예를 들어 여러 드레인 전압에서 Id-Vg 곡선을 구하려면 다음과 같이 써요.

```python
from simtcad.parallel import run_curves

if __name__ == "__main__":
    result = run_curves(
        "mosfet",
        [{"fixed_biases": {"drain": vd}} for vd in (0.05, 0.1, 0.5, 1.0)],
        output_root="results",
        device={"L_gate_um": 1.0, "t_ox_nm": 15.0, "workfunction_shift": -0.56},
        solve={"terminal": "gate", "start": 0.0, "stop": 2.0, "steps": 21},
        jobs=4,
    )
    for node in result.nodes:
        print(node.params, node.csv_path)
```

각 곡선 딕셔너리는 TOML `[sweep]` 파라미터와 같은 규칙을 따라요.
TOML에서는 이렇게 쓸 수도 있어요.

```toml
[sweep]
fixed_biases = [{ drain = 0.05 }, { drain = 0.1 }, { drain = 0.5 }, { drain = 1.0 }]
```

## 오류가 난 경우

병렬 실행 중 한 노드에서 오류가 나도 나머지 노드는 계속 실행돼요.
성공한 노드는 매니페스트의 `nodes`에, 실패한 노드는 별도의 `failures` 목록에 기록돼요.
실패 기록에는 노드 ID, 파라미터, 오류 내용, 트레이스백이 들어가요.
같은 목록을 `result.failures`로도 확인할 수 있고, 명령어는 종료 코드 1을 반환해요.
순차 실행은 이전과 같이 원래 예외를 즉시 발생시켜요.

`run_parallel`도 나머지 작업을 마친 뒤 실패한 항목이 있으면 `ParallelRunError`를 발생시켜요.
이 예외의 `results`와 `failures`에서 전체 결과를 볼 수 있어요.
`return_errors=True`를 주면 예외 대신 실패한 위치에 `ParallelFailure` 객체를 넣어서 반환해요.
작업자 프로세스가 갑자기 종료되면, 그 때문에 중단된 다른 작업은 다시 실행하고 이미 끝난 작업의 결과는 유지해요.
오류 없이 수렴에 실패한 시뮬레이션은 순차 실행과 마찬가지로 `converged=false`인 일반 노드 결과로 남아요.

## 성능

8코어 컴퓨터에서 다른 시뮬레이션 작업이 CPU를 사용하고 있는 동안 측정했어요.
2차원 다이오드의 도핑 조건 8개를 각각 바이어스 40점에서 계산했고, 병렬 작업자마다 수치 계산 스레드를 하나씩 사용했어요.
측정 시간에는 작업자 프로세스를 시작하고 결과를 저장하는 시간이 포함돼요.

| 작업자 수 | 1차 (초) | 2차 (초) | 평균 시간 기준 속도 향상 |
| --- | ---: | ---: | ---: |
| 1 | 8.377 | 8.159 | 1.00배 |
| 2 | 4.608 | 4.535 | 1.81배 |
| 4 | 2.595 | 2.576 | 3.20배 |

이 측정에서는 모든 실행의 애노드 전류가 비트 단위까지 같았어요.
아주 작은 스윕은 프로세스를 시작하는 고정 비용 때문에 병렬 실행이 오히려 느릴 수 있어요.
위 수치는 소프트웨어 성능을 측정한 것으로, 물리 모델을 검증한 결과가 아니에요.
GPU 솔버 벤치마크는 나중에 더 큰 장비에서 진행할 예정이에요.
