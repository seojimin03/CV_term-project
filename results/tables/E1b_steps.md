| 단계 | correct 합 | precision 평균 | down1.5 | down2.0 | down3.0 | rot15 | rot30 | rot90 |
|---|---|---|---|---|---|---|---|---|
| B0 baseline (lecture) | 417 | 38% | 39/26% | 83/38% | 22/18% | 32/24% | 105/50% | 136/72% |
| B1 + edge rejection | 196 | 59% | 27/59% | 36/62% | 12/34% | 29/62% | 56/69% | 36/69% |
| B2 + sub-pixel/scale localization | 184 | 68% | 25/60% | 34/69% | 14/40% | 26/72% | 57/88% | 28/78% |
| B3 + orientation weighting & peak interpolation | 198 | 69% | 19/50% | 36/80% | 16/55% | 45/79% | 54/84% | 28/68% |
| B4 + window scaled by sigma | 201 | 82% | 37/92% | 28/74% | 15/65% | 48/91% | 46/85% | 27/84% |
| B5 + secondary orientations (FINAL) | 272 | 81% | 50/93% | 37/64% | 17/71% | 68/90% | 66/89% | 34/83% |
