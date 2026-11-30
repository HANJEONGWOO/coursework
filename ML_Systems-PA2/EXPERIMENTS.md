# PA2 정책과 검증 기록

이 브랜치의 정책은 8B에 28×TP1 + 2×TP2를 배치하고, 70B에서 미완료 Long prefill을 우회하며, 400B에서는 8K RAG가 대기할 때 빈 Long 복제본을 256토큰 Chat에 빌려준다. 16개 실험의 전체 측정값과 검증 결과는 [후속 실험 보고서](experiments/ranked/report.html)에 정리했다.

## 기준 커밋 `884497a`까지의 실험

당시 제출 코드는 `student.py` 한 파일이었다. 8B는 진행 중인 decode를 보호하는 작업량 기반 라우터를, 400B는 긴 문맥 요청을 분리하는 라우터를 사용한다. 70B는 독립 입력에서 개선이 재현되지 않은 후보들을 제외하고 제공된 기본 정책을 유지한다. GPU 배치는 각각 32×TP1, 16×TP2, 2×TP16이다.

최종 `student.py`로 여섯 공개 case를 모두 완료했다. 종합 성능 점수는 기본 정책 72.90점에서 78.42점으로 개선됐다. 독립 생성 seed 202에서는 모델별 동결 정책의 native 실측을 공식 집계 규칙으로 합산한 점수가 75.10점에서 79.08점으로 개선됐다. 이 값은 성능 점수이며 수업의 순위 기반 최종 성적은 아니다.

8B 라우터는 공개 FLOP·HBM·통신 상수로 prefill과 decode 시간을 추정한다. 각 후보에서 prefill을 아직 끝내지 않은 resident 요청, 조건부 기대 잔여 출력량, 길이 패딩, 기존 decode에 미치는 간섭을 비교한다. `generated_tokens == 0`인 요청에는 대기 중인 요청과 실행 중인 요청이 모두 포함될 수 있다. `MAX`를 실제 출력 길이로 간주하지 않으며, 실제 EOS나 미래 요청은 사용하지 않는다. 이 계산은 라우팅 휴리스틱이며 `lru_cache`는 그 순수 계산 결과만 보관한다. 성능 측정에는 제공된 ASTRA를 그대로 사용한다.

400B에서는 ID 0 복제본이 Chat/RAG를, ID 1이 prompt 16,384 이상인 긴 요청을 우선 처리한다. 선호 복제본이 현재 후보에 없으면 유효한 다른 후보를 선택한다. 긴 prefill이 두 복제본을 동시에 막는 현상을 줄이는 것이 목적이다.

공개 case별 native 실측은 다음과 같다.

| Case | 기본 정책 | 선택 정책 | 차이 |
|---|---:|---:|---:|
| small | 86.31 | 86.33 | +0.03 |
| small-shift | 80.84 | 85.73 | +4.89 |
| medium | 82.63 | 82.63 | 0.00 |
| medium-shift | 54.67 | 54.67 | 0.00 |
| large | 96.82 | 96.09 | −0.73 |
| large-shift | 44.63 | 84.63 | +39.99 |
| 종합 | 72.90 | 78.42 | +5.52 |

종합 점수는 세 모델 평균의 75%와 최저 모델 점수의 25%를 합한다. 단순히 여섯 case 점수를 평균한 값이 아니다. 표의 차이는 반올림 전 점수로 계산했다. `large-shift`에서 목표를 통과한 요청은 Chat 12/22→22/22, RAG 2/10→10/10, Long 9/11→10/11로 늘었다. 일반 `large`에서는 전 요청이 계속 통과하지만 latency margin이 줄어 0.73점 낮아진다.

원본 기본 정책은 [보존 파일](experiments/baseline/student.py)에 있고, 최초 전체 실행은 [기본 정책 결과](results/run-20261130-121113-2c663e/summary.json)에 보관했다. [최종 전체 실행](results/run-20261130-123430-38cdf8/index.html)은 여섯 case 모두 `complete`이며, 제출 파일과 실행 당시 코드 복사본의 SHA256이 일치한다. 정확한 비교값과 원본 경로는 [기계 판독용 비교 기록](experiments/comparison.json)에 있다.

최종 제출 파일 SHA256: `463b2d5c34ed5d5e3a74906d0238032ad50cc8a89635b3abd14a5513f56e87ca`.

대시보드의 이전·최초 실행 비교는 같은 입력의 실행 순서를 기준으로 하므로, 첫 실행이 다른 실험 정책인 경우 이 보고서의 starter 대조군과 다를 수 있다. 위 표는 보존한 기본 정책의 전체 실행과 비교한다.

독립 입력은 [생성기](experiments/validation/generate_holdouts.py)가 `public/distribution.json`의 모델, 요청 길이, 출력 길이, Dirichlet 유형 비율, 도착 cohort 법칙을 이용해 만든다. 교수자의 비공개 generator와 같은 seed의 trace를 재현한다고 주장하지 않는다. 공개 입력은 후보 선택에 사용했으며, 별도 seed는 선택한 정책의 다른 요청 구성에 대한 검증에 사용했다.

| Seed 202 조건 | 기본 정책 | 선택 정책 |
|---|---:|---:|
| 8B steady | 86.32 | 86.33 |
| 8B shift | 79.04 | 85.49 |
| 70B steady | 83.80 | 83.80 |
| 70B shift | 55.21 | 55.21 |
| 400B steady | 96.80 | 95.27 |
| 400B shift | 60.65 | 87.55 |
| 종합 | 75.10 | 79.08 |

Seed 202의 선택 정책 결과는 모델별 동결 컴포넌트를 공식 native 경로로 측정한 뒤 공식 `score_rubric.aggregate`로 합산했다. 통합 파일 자체를 이 seed로 새로 native 실행한 결과라고 표기하지 않는다. 대신 각 모델 원본과 통합 코드의 배치·라우팅 동일성을 실제 기록 재생으로 검증했다. 추가 seed 303의 8B에서도 steady 84.95→86.22, shift 78.58→83.87로 개선됐다.

개선이 모든 지표에서 동시에 일어나는 것은 아니다. Seed 202의 400B shift는 drain이 66.73초에서 106.89초로 늘지만 모든 요청이 SLO를 통과하여 점수가 높아진다. 또한 공개 `large`와 독립 400B steady에는 작은 점수 하락이 있다. 새 비공개 입력에서 동일한 개선 폭이나 경쟁 순위를 보장하지 않는다.

70B의 배치·라우팅 대안은 공개 결과만으로 채택하지 않았다. 첫 후보는 공개 모델 평균을 68.65→74.81로 높였으나 독립 seed 202에서 69.50→67.65로 떨어졌다. 8B에서 선택한 식의 상수만 70B로 옮긴 두 번째 대조군도 공개 평균은 70.44였지만 새 seed 303에서 71.99→71.00으로 떨어졌다. 두 후보는 동결한 상태에서 검증했으며, 해당 seed에 맞춰 다시 튜닝하지 않고 제외했다. 정확한 값과 원본 경로는 [70B 선택 근거](experiments/medium/decision.json)에 있다.

검증은 다음 범위를 포함한다.

- `python3 run.py --check --all`: 최종 배치와 기본 라우팅 검사 6개 case 통과.
- `python3 run.py --all`: 최종 제출 파일 그대로 공개 6개 case 모두 완료, 종합 78.4247584074점. 모든 case에서 `timing_cache_used=false`.
- `python3 experiments/validation/probe_policy.py --policy student.py`: 432개 합성 상태 검사 통과. 빈 resident, 단일 후보, 불연속 후보 ID, 진행도와 8개를 넘는 resident 목록을 포함한다.
- [통합 검토](experiments/validation/final_review.json): 공개 6개·seed 202의 6개·seed 303의 8B/70B 4개, 총 16개 기록의 1,018개 라우팅 결정과 배치가 원본 정책과 일치한다. 하나의 격리 worker에서 모델을 반복 전환한 경우도 확인했다. 이는 동작 동일성 검사이며 추가 시간 측정은 아니다.
- 최종 학생 소스는 허용 목록에 있는 `tp_api`와 `functools`만 import한다. 파일 IO, trace/미래 EOS 조회, 평가 엔진 접근이 없다.
- 제공된 엔진·채점기·공개 입력은 수정하지 않았다. 원래 추적 파일 중 변경한 것은 `student.py`이다.

실험은 Linux, Python 3.12.3, 지정된 native ASTRA 빌드에서 수행했다. 처음에 CMake가 없어 사용자 캐시의 별도 Python 환경에 CMake 3.31.10을 설치한 뒤 제공된 `setup.py`를 실행했다. ASTRA 실행 파일 SHA256은 `229d6eb7abebd2e404fb078c47393726dbc8ae0fbfe731d0142a8d741999cba4`이다. 기록된 성능 점수는 timing cache 없이 native 이벤트로 계산했다. 여러 실험을 병렬 실행했으므로 wall-clock 실행 시간은 정책 성능 비교에 사용하지 않았다.

현재 환경에서 재현하는 기본 명령은 다음과 같다.

```bash
cd /home/hjw/git/coursework/ML_Systems-PA2
python3 run.py --check --all
python3 run.py --all
```

새 Linux 환경에서 CMake 등 빌드 도구가 이미 있다면 `python3 setup.py`를 먼저 실행한다. 이번 작업처럼 사용자 캐시에 CMake를 설치해야 하는 경우에는 다음을 사용할 수 있다.

```bash
python3 -m venv "$HOME/.cache/pa2/build-tools"
"$HOME/.cache/pa2/build-tools/bin/python" -m pip install cmake==3.31.10
PATH="$HOME/.cache/pa2/build-tools/bin:$PATH" python3 setup.py
```

선택한 컴포넌트로 같은 제출 파일을 재구성하는 명령은 다음과 같다.

```bash
python3 experiments/integrate.py \
  --small experiments/small/tp1_d0.25_i4.py \
  --medium experiments/baseline/student.py \
  --large experiments/large/isolate.py \
  --output student.py
```

별도 입력을 생성하고 최종 파일을 그 입력에서 새로 측정하려면 다음을 실행한다.

```bash
python3 experiments/validation/generate_holdouts.py --seeds 202 303
python3 experiments/validation/evaluate.py --policy student.py \
  --cases experiments/validation/cases/*-s202.json
```

실험용 정책, 측정 요약과 재현 도구는 `experiments/`에 보관한다. 대용량 native 기록과 빌드 산출물은 로컬에 유지하면서 `.gitignore`로 Git 추적에서 제외했다. 제출 코드는 다른 실험 파일에 의존하지 않는다. 과제의 AI 사용 규정에 따른 기록은 [AI 활용 보고서](AI_USAGE.md)에 있다. 과제 포털 제출은 수행하지 않았다.
