# [2026-2] Computer Vision Term Project — Panorama

스마트폰 영상에서 프레임을 뽑아 key-point 검출, 기술, 매칭, RANSAC 호모그래피, 워핑, 블렌딩으로 파노라마를 만들고 각 단계의 선택지를 비교한다.

## 데이터

| Set | 원본 영상 | 프레임 | 추출 명령 |
|---|---|---|---|
| Set 1 (제자리 회전) | IMG_8842.MOV | data/set1_e30/ (17장) | `python extract_frames.py data/videos/IMG_8842.MOV --every 30 --hfov 65 -o data/set1_e30` |
| Set 2 (옆으로 이동) | IMG_8832.MOV | data/set2_e30/ (24장) | `python extract_frames.py data/videos/IMG_8832.MOV --set 2 --every 30 -o data/set2_e30` |

원본 영상 링크: (업로드 후 추가)

촬영: iPhone 14 Pro, 메인 1× 렌즈, 3840×2160, 30 fps, AE/AF 잠금, 영상 손떨림 보정 on(기본 카메라 앱에서 끌 수 없음).

## 환경

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 실행

(작성 예정: `python src/run.py --exp E1a` ...)
