# ai_log

형식: 날짜 / 무엇을 물었나 / 받은 답 / 유지·수정한 것과 이유 / 발견한 오류
사용 도구: Claude (claude.ai)

## 2026-12-12 (토)

| 물은 것 | 받은 답 | 유지·수정 | 발견한 오류 |
|---|---|---|---|
| 인수인계 문서 기준으로 오늘 할 일 정리 | 일몰 전 촬영 우선, 실내 대안, 시간표 | 실내(실습실)로 결정 | - |
| 이 장소에서 어떻게 찍나, Set 2용 물체 | 흰 벽/천장 피하기, 렌즈 축 회전, 책/박스를 0.5~1 m에 | 카트에 책 올려서 사용 | - |
| 두 장소 중 어디가 나은가 | 실습실(텍스처 분포, 조명) | 유지 | - |
| 각 테이크 평가 | summary.json, 프레임 시트, 세로 밀림, 회전각 직접 측정 | 매번 재촬영 판단에 사용 | 아래 1, 2 |
| 손떨림 보정이 감점인가 | 아님. PDF 4장은 on/off 기록만 요구 | 보고서에 기록 | - |
| Set 2는 회전하며 걸어야 하나 | 아님. 게걸음이 맞음 (PDF 2.1, extract_frames.py 근거) | 유지 | - |

### 발견한 AI 오류

1. **각도 추정 오차 (이전 대화 + 오늘)**: 이전 대화에서 Claude가 extract_frames.py의 선형 각도 추정이 실제보다 최대 13% 작다고 했음. 오늘 다시 계산하니 hfov 70° 기준 화면 중앙에서 약 15%(1.146배). 그런데 더 큰 문제는 hfov 70° 가정 자체가 틀렸다는 점(실측 1080p 약 62°, 4K 약 65°). 두 오차가 반대 방향이라 일부 상쇄됨. → 직접 hfov를 재서 `--hfov 65`로 추출.
2. **노출 잠금 판단**: Claude가 인접 프레임 겹침 영역의 밝기 비율이 ±3% 안이라 노출이 지켜진 것으로 보인다고 답함. 내가 메타데이터에 잠금 여부가 남는지 묻자 Claude가 프레임별 메타데이터를 분석했고, 노출 시간과 게인이 계속 바뀌는 걸 확인(자동 노출). JPEG 감마와 iPhone 톤 매핑이 밝기 변화를 줄여서 비율 검사가 둔감했던 것으로 봄. → 잠금 표시 확인 후 재촬영, 메타데이터로 고정 확인.

### 확인이 필요한 AI 주장 (아직 미검증)

- 메타데이터 필드 의미(노출 시간, 게인)는 Claude가 값 패턴으로 추정. 잠금 영상에서 고정된다는 대조 결과는 있지만 공식 문서는 없음.
- E8의 1/cos³θ 근사 (이전 대화).

### 코드

| 파일 | 물은 것 | AI가 쓴 것 | 내가 확인/수정한 것 |
|---|---|---|---|
| src/filters.py, tests/check_filters.py | 4단계 filters.py 작성 | load_gray, gaussian_kernel(반경 ceil(3σ), 정규화), reflect 패딩 separable convolution, 중심차분 gradient, cv2 대조 스크립트 | cv2.GaussianBlur(BORDER_REFLECT_101)와 최대 오차 1e-15 수준, gradient 오차 0 확인. (검토 후 수정 사항 기록) |
| src/harris.py, tests/check_harris.py | 5단계 Harris | 구조 텐서 + 가우시안 창, R = det − k·tr², 3×3 NMS, 상대 임계값, 테두리 제외, rot90/체커보드 검사 | 상대 임계값 0.01 → 0.001로 수정(실제 프레임에서 개수가 너무 적었음) |
| src/sift_detect.py, tests/check_sift_detect.py | 6단계 SIFT 검출 | 증분 블러 scale space, 슬라이싱 decimation, DoG, 분리형 3×3×3 max로 26-이웃 극값, contrast 0.03, 블롭/rot90 검사 | (검토 후 기록) |
| src/sift_desc.py, src/match.py, tests/check_desc_match.py, tests/diag_e1b_edges.py | 7단계 디스크립터 + ratio test | baseline 디스크립터(36-bin 방향, 회전 16×16, 4×4×8, 단위 정규화), 행렬곱 기반 NN + ratio test, 예비 baseline 표, 에지형/코너형 분리 진단 | (검토 후 기록) |
| src/homography.py, chain.py, warp.py, blend.py, pipeline.py, run_first_panorama.py, tests/check_homography.py | 8~9단계 | Hartley 정규화 + DLT + 대칭 transfer error + 적응형 RANSAC + 반복 refit, 체이닝/캔버스, inverse·forward 워핑, 행별 α 밴드 블렌딩, 파이프라인 | AI가 처음 쓴 단일 refit이 합성 테스트에서 0.55 px로 나와 반복 refit으로 수정 (AI 출력 오류 사례 3) |

## 2026-12-14 (월)

| 물은 것 | 받은 답 | 유지·수정 | 발견한 오류 |
|---|---|---|---|
| 예측을 IV 도입부 vs 실험별 첫 문단 | 실험별 첫 문단 + 도입부에 커밋 근거 | 실험별로 작성. E9 예측은 내 생각 그대로 유지(구체화 제안은 받지 않음) | - |
| 예측 검토 | E1b의 clip 설명이 다른 개념(PPO)이라는 지적 등 | (반영 여부 기록) | - |
| E1b 진행 | 플래그 기반 개선 + 실패 진단 지표(repeat, ori_err, near_miss) | 유지 | - |
| E5 hole 계산 | AI가 쓴 footprint 정의가 반 픽셀 넓어 inverse에서도 hole이 셈해짐 | 정의 수정 | **AI 오류 4**: hole 정의 버그 |
| E8 | 이전에 AI가 제시한 1/cos³θ 근사 | 프레임 중심에만 맞는 근사였음. 면적 stretch는 크게 과소평가 | **AI 오류 5**: 근사의 적용 범위를 말하지 않음 |
| 체크포인트 검사 | AI가 체크포인트와 파이프라인 H를 대조해 쌍 1-2의 RANSAC 조기 종료를 찾음 | min_iter 하한 추가 | **AI 코드 결함 6**: 적응형 종료만 쓴 RANSAC이 일부 시드에서 국소 합의 집합에 멈춤 |
| 마킹 도구 | AI가 만든 도구가 5점에서 멈추지 않아 0-1에 8점이 찍힘 | 5점 후 자동으로 다음 쌍, --redo 옵션 추가 | 도구 결함 |

## 2026-12-15 (화)

| 물은 것 | 받은 답 | 유지·수정 | 발견한 오류 |
|---|---|---|---|
| 보고서용 그림·표 | tools/make_tables.py: results/*.json에서만 그림 7장(results/report_figs), 표 11개(results/tables) 생성 | (검토 후 기록) | - |
| 보고서 Ⅳ 결과·해석, Ⅴ 분석 초안 | Claude가 Term Project_12223552_서지민_초안.docx에 작성 (원본 docx는 그대로). 예측 문단은 내가 쓴 원문 그대로 둠 | (내가 고친 문장을 여기에 기록) | 초안 작성 스크립트가 목차 줄을 실험 제목으로 인식해 목차에 본문을 넣었던 버그, E9 결과가 빠졌던 버그 → 수정 |
