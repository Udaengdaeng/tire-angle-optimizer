# Tire Cross-Stacking Angle Optimizer

타이어 규격을 입력하면 크로스 적재 패턴의 최적 각도와 pitch 조합을 탐색하는 Streamlit 앱입니다.

## 포함 파일

- `app.py`: Streamlit 메인 앱
- `requirements.txt`: Streamlit Cloud 설치 패키지
- `README.md`: 사용 설명

## 실행 방법

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud 배포

1. GitHub에 새 Repository 생성
2. `app.py`, `requirements.txt`, `README.md` 업로드
3. Streamlit Cloud에서 해당 Repository 연결
4. Main file path는 `app.py`로 지정

## 입력값

- 단면폭 SW [mm]
- 편평비 AR [%]
- 림 직경 [inch]
- 끼임 허용 여유 `FIT_TOL_MM`
- 최대 충돌 허용 면적
- 검사 격자 간격 `GRID_STEP`
- 각도 및 pitch 탐색 범위

## 출력값

- 최적 각도 θ
- `pitch_x`, `pitch_y`, `row_shift`
- 평치 대비 밀도
- 중앙 타이어 기준 끼임/충돌 판정 시각화
- 전체 후보 탐색 결과 CSV 다운로드

## 의도적으로 제외한 기능

기존 코드의 전체 컨테이너 offset 탐색, 컨테이너 투영 배치, hybrid filling 과정은 제외했습니다. 이 앱은 “최적 각도와 기본 크로스 패턴 탐색”까지만 수행합니다.
