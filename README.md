# [2026-2] Computer Vision Term Project — 스마트폰 영상 파노라마

스마트폰으로 찍은 영상에서 프레임을 뽑아 key-point 검출 → 기술 → 매칭 → RANSAC 호모그래피 → 체이닝 → 워핑 → 블렌딩으로 파노라마를 만들고, 각 단계의 선택지를 내 데이터로 비교했다(E1a~E9). 보고서의 모든 숫자는 아래 명령으로 다시 만들 수 있다.

## 환경

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # numpy, opencv-python, matplotlib
```

라이브러리 사용 범위 (과제 2.2): OpenCV는 이미지·비디오 I/O, 색 변환, 그리기에만 쓰고, 그 밖의 계산은 NumPy와 `numpy.linalg`로 직접 구현했다. `cv2.findHomography`, `cv2.SIFT_create` 등은 `tests/`의 교차 확인과 촬영 검증에서만 쓰고 결과 산출에는 쓰지 않는다. `tools/make_tables.py`는 그림 확대 위치를 찾는 데만 `cv2.GaussianBlur`를 쓴다.

## 데이터

| Set | 원본 영상 | 프레임 | 추출 명령 |
|---|---|---|---|
| Set 1 (제자리 회전, 약 72°) | IMG_8842.MOV | `data/set1_e30/` 17장 | `python extract_frames.py data/videos/IMG_8842.MOV --every 30 --hfov 65 -o data/set1_e30` |
| Set 2 (옆으로 2~3 m 이동) | IMG_8832.MOV | `data/set2_e30/` 24장 | `python extract_frames.py data/videos/IMG_8832.MOV --set 2 --every 30 -o data/set2_e30` |
| E7용 Set 1 | IMG_8842.MOV | `data/set1_e5`, `set1_e15`, `set1_e60` | 위 명령에서 `--every 5 / 15 / 60`, `-o data/set1_e<N>` |

- 촬영: iPhone 14 Pro, 메인 1× 렌즈, 3840×2160, 30 fps, AE/AF 잠금, 영상 손떨림 보정 on(기본 카메라 앱에서 끌 수 없음). `--hfov 65`는 4K 영상에서 직접 잰 값이다(보고서 Ⅱ).
- 원본 영상은 파일당 100 MB를 넘어 저장소에 커밋하지 않고 GitHub Releases에 올렸다: https://github.com/seojimin03/CV_term-project/releases/tag/original-video (IMG_8842.MOV, IMG_8832.MOV)
- 각 폴더의 `summary.json`이 촬영 검사 결과(sweep, 회전 속도, 선명도, 경고)다.
- 체크포인트: `data/set1_e30/check_points.json` — 인접 16쌍 × 5점을 추출 프레임에서 손으로 찍었다(`tools/mark_checkpoints.py`, 확대 뷰어로 클릭만 기록하고 매칭 결과는 쓰지 않음). 형식 `{"0-1": [[x, y, x', y'], ...]}`.

## 실행: 실험 하나당 명령 하나

```bash
python src/run.py --exp E1a        # 검출기: Harris vs SIFT (인접 쌍 + 축소 1.5/2/3×)
python src/run.py --exp E1b        # SIFT 개선 단계, ablation, 기각한 개선
python src/run.py --exp E2         # ratio test off / 0.6 / 0.75 / 0.9
python src/run.py --exp E3         # 4점 vs refit × 정규화 유/무 (체크포인트 오차)
python src/run.py --exp E4         # RANSAC 반복 20/100/500 × τ 1/3/10, 시드 10개
python src/run.py --exp E5         # forward/inverse × nearest/bilinear hole 수
python src/run.py --exp E6         # 블렌딩 밴드 0/10/50/200/겹침 전체
python src/run.py --exp E7         # 프레임 간격 5/15/30/60
python src/run.py --exp E8         # 기준 프레임: 첫 프레임 vs 중간
python src/run.py --exp E9         # Set 2에 같은 파이프라인
python src/run.py --exp panorama   # Set 1 최종 파노라마
python tools/make_tables.py        # 보고서 그림(results/report_figs)과 표(results/tables)
```

결과는 `results/<실험>.json`(E1b는 `results/E1b/summary.json`)에 저장되고, 보고서의 표와 그림은 이 파일에서만 만든다. 난수는 시드를 고정했다(RANSAC `seed=0`, E3·E4는 시드 0\~9). 실험별 실행 시간은 노트북 CPU에서 10초\~3분 정도다(E1b가 가장 오래 걸림).

## 결과: Set 1 vs Set 2

![Set 1 vs Set 2](results/report_figs/readme_set1_vs_set2.png)

| | Set 1 (제자리 회전) | Set 2 (옆으로 이동) |
|---|---|---|
| 프레임 | 17장 | 24장 |
| 인접 쌍 inlier 비율 평균 | 86% | 41% |
| 결과 | 이음매가 거의 보이지 않음 | 가까운 카트·모니터가 번지고 비틀림 |

카메라 중심이 고정된 Set 1은 호모그래피 하나로 인접 프레임이 맞는다. Set 2는 카메라가 옆으로 움직여 깊이마다 시차가 달라서, RANSAC이 가장 큰 평면 하나에만 맞추고 나머지는 어긋난다. 그림은 `python tools/make_readme_compare.py`로 다시 만든다.

## 코드 구조: 단계 하나당 함수 하나

| 단계 | 파일 | 함수 |
|---|---|---|
| 필터 (가우시안, gradient) | `src/filters.py` | `gaussian_kernel`, `convolve_separable`, `gradients` |
| Harris 검출 (고정 스케일) | `src/harris.py` | `detect_harris` |
| SIFT 검출 (scale space, DoG, 26-이웃 극값) | `src/sift_detect.py` | `build_scale_space`, `build_dog`, `find_extrema` (`detect_sift`가 묶음) |
| SIFT 디스크립터 | `src/sift_desc.py` | `describe` (E1b 개선은 각각 키워드 플래그) |
| 매칭 (NN + ratio test) | `src/match.py` | `match_nn_ratio` |
| 호모그래피 (정규화 DLT + RANSAC) | `src/homography.py` | `normalize_points`, `dlt`, `ransac_homography` |
| 체이닝, 캔버스 | `src/chain.py` | `chain_homographies`, `compute_canvas` |
| 워핑 | `src/warp.py` | `warp_inverse`, `warp_forward` |
| 블렌딩 (α 밴드) | `src/blend.py` | `alpha_blend` |
| 전체 흐름 | `src/pipeline.py` | `pairwise`, `composite`, `stitch` |
| 고정한 SIFT 설정 (E1b 결과) | `src/sift_config.py` | git tag `sift-final` |

검증 스크립트는 `tests/` (cv2와의 대조, 합성 데이터, rot90), 로그는 `logs/` (`predictions.md`는 실험 전 예측, `dev_log.md`는 날짜별 실패·수정, `ai_log.md`는 생성형 AI 사용 기록).

## 참고

- D. G. Lowe, Distinctive image features from scale-invariant keypoints, IJCV 2004 (SIFT, E1b 개선의 출처)
- R. Hartley, In defense of the eight-point algorithm, TPAMI 1997 (좌표 정규화)
- M. A. Fischler, R. C. Bolles, Random sample consensus, CACM 1981 (RANSAC)
- O. Chum, J. Matas, J. Kittler, Locally optimized RANSAC, DAGM 2003 (반복 refit과 같은 아이디어)
- C. Harris, M. Stephens, A combined corner and edge detector, 1988
- 과제 제공 코드: `extract_frames.py`, `test_pairs.py` (수정하지 않음)
- 코드 작성에 생성형 AI(Claude)를 사용했다. 무엇을 맡기고 무엇을 고쳤는지는 `logs/ai_log.md`와 보고서 부록에 있다.
