# TFT 모델 도식도용 정리 (현재 구현 기준)

아래 내용은 현재 코드 구현(`Grads/SP500`) 기준이다.  
도식도 제작 시, 이 문서를 그대로 블록화해서 사용하면 된다.

---

## 1. Strategy Motivation

- 선형 팩터 결합만으로는 시점별 비선형 상호작용을 잡기 어렵다.
- 같은 특성이라도 시장 상태에 따라 중요도가 달라진다.
- TFT는
  - 시점별 특성 선택(Variable Selection),
  - 과거 시점 선택(Attention),
  - 자산/섹터별 정적 컨텍스트(static context)
  를 동시에 반영한다.

---

## 2. 현재 사용 설정 (핵심 하이퍼파라미터)

- Task: 분류 (상승/하락), `p_up` 예측
- Lookback: `60` 영업일
- Horizon: `20` 영업일
- Stride: `1` (데일리 롤링)
- Model:
  - `d_model=64`
  - `nhead=4`
  - `n_layers=2`
  - `d_ff=128`
  - `drop=0.1`
- Rolling 학습:
  - train `5년`, test `1년`, step `1년`

---

## 3. 입력 구조

### 3-1. 입력 텐서

- `x_past_observed`: `(B, 60, 43)`  
  관측 특성(가격/모멘텀/변동성/유동성/기술지표)
- `x_known_past`: `(B, 60, 8)`  
  달력 known feature (dow/month/day sin-cos, 월말/월초)
- `x_known_future`: `(B, 20, 8)`  
  미래 구간 known feature
- `x_past_valid`: `(B, 60)`  
  과거 유효 마스크
- `asset_id`, `sector_id`: 정적 임베딩 입력

### 3-2. 관측 특성 그룹 (43개)

- Price: `ret1, ret5, ret10, price_z, dist_ma20, breakout, ret1_cs_rank`
- Momentum: `m1, m3, m6, m12, ma5, ma20, ma60, ma120, macd, macds, m1_cs_z`
- Volatility: `vol5, vol10, vol20, vol60, vol120, volz, volma20, volma_r, trange, idv, volshock, vol20_cs_z`
- Liquidity: `turnover, amihud, sprd, pimpact`
- Technical: `rsi14, sto_k, sto_d, boll_up, boll_low, boll_w, high52, low52, hlr`

---

## 4. 모델 본체 구조 (도식도 핵심)

### Step 1) Static Context

- `asset_id` 임베딩 + (옵션) 섹터 계층 임베딩 합산
- GRN 통과 후 static context 생성
- 이 컨텍스트가 이후 VSN, GRN, LSTM 초기 상태에 들어감

### Step 2) Variable Selection Network (VSN)

- Past VSN 입력: `[x_past_observed, x_known_past]`
- Future VSN 입력: `x_known_future`
- 출력:
  - 선택된 시계열 표현 `(B, T, d_model)`
  - feature weight:
    - `past_weights`: `(B, 60, n_past_feat)`
    - `future_weights`: `(B, 20, n_known_feat)`

### Step 3) Temporal Encoder/Decoder

- Past 경로: Encoder LSTM
- Future 경로: Decoder LSTM
- 둘 다 gated residual + GRN으로 post-processing

### Step 4) Interpretable Attention

- Decoder query가 Encoder key/value를 참조
- 과거 60일 중 어떤 시점이 중요한지 attention으로 집계
- `attention`: `(B, 20, 60)` (해석 저장 시 주로 마지막 디코더 스텝 사용)

### Step 5) Head

- 최종 `logits`: `(B, 20, 2)`
- 실제 점수는 `logits[:, -1, :]`의 softmax:
  - `p_up = P(y=1 | t0 시점 정보)`

---

## 5. 라벨/시간축 정의 (룩어헤드 방지 이해용)

- 윈도우 시작을 `s`라고 하면,
  - `t0 = s + lookback - 1` (과거 60일의 마지막 날짜)
- 라벨은 `t0 -> t0+20` 수익률 부호
- 즉, `t0` 시점 데이터로 `t0+20` 방향을 예측
- `stride=1`이라 이후 매 영업일 롤링으로 샘플 생성

---

## 6. 스코어에서 포트폴리오로 가는 과정 (비중 계산 포함)

### 6-1. 스코어 필터링

- 날짜별 cross-section에서 `p_up` 랭크 계산
- 상위 `select_pct`만 선택 (`final_score`)

### 6-2. 백테스트 분할

- 선택된 종목을 날짜별 quantile(`q1~q5`)로 분할

### 6-3. 비중 계산

- Equal weight:
  - 각 종목 동일 금액 배분
- Cap weight:
  - 시총 비중(`mcap/sum(mcap)`)으로 금액 배분

### 6-4. 거래비용 반영

- 목표 수량과 기존 수량 차이로 거래대금 계산
- `cost = turnover * (bps/10000)`
- 비용 반영 후 목표 수량을 스케일 다운하여 체결

---

## 7. 해석 지표 (feature 비교 핵심)

아래는 서로 목적이 다른 지표다. 같은 feature가 상위로 안 나와도 정상이다.

### 7-1. `past_weight`

- 정의: VSN이 모델 내부에서 해당 특성에 준 평균 가중치
- 의미: "모델이 입력 표현을 만들 때 얼마나 자주/강하게 참고했는가"
- 주의: 사용 빈도/중요도이지, 방향성(+, -) 자체를 말하지는 않음

### 7-2. `rel_corr`

- 정의: `Corr(feature_value, p_up)` (사후 통계)
- 의미: "특성값이 클수록 모델의 상승확률이 같이 올라가는가/내려가는가"
- 주의: 내부 attention/비선형 경로를 단순 상관으로 요약한 값

### 7-3. `rel_slope`

- 정의: `Cov(feature_value, p_up) / Var(feature_value)`
- 의미: feature가 1 단위 움직일 때 `p_up`이 얼마나 변하는지의 선형 기울기 근사

### 7-4. `ret20_corr` (이번에 추가)

- 정의: `Corr(feature_value, realized_20d_return)`
- 의미: 모델 출력이 아니라 실제 미래수익률과의 관계
- 목적: `x vs p_up` 관계와 `x vs realized_return` 관계를 분리 점검

### 7-5. `pert_eff`

- 정의: feature를 `+delta/-delta`로 교란했을 때 `p_up` 변화량의 평균
- 의미: 민감도 기반 "국소 인과 근사" (완전 인과는 아님)

---

## 8. 왜 `past_weight` 상위와 `rel_corr` 상위가 다를 수 있나?

- `past_weight`는 모델 내부 조합 단계의 중요도
- `rel_corr`는 출력 확률과의 사후 통계 관계
- 따라서 아래 상황이 가능:
  - A 특성: 자주 쓰이지만(높은 past_weight) 단독 방향성은 약함(낮은 rel_corr)
  - B 특성: 자주 쓰이진 않지만 특정 구간에서 방향성이 강함(낮은 past_weight, 높은 |rel_corr|)

즉, 두 지표는 "모순"이 아니라 "역할이 다름"으로 해석해야 한다.

---

## 9. Past versus Relation 해석 프레임 (쉬운 버전)

- x축: `past_weight` (내부 참고도)
- y축: `rel_corr` (상승확률 동행성)

사분면 해석:

- 우상단: 많이 참고 + 상승확률과 양의 동행
- 우하단: 많이 참고 + 상승확률과 음의 동행
- 좌상단: 참고도 낮지만 상승 신호가 선명할 수 있음
- 좌하단: 참고도 낮고 음의 방향 신호

실무 팁:

- 후보 선별: `past_weight` 높은 축 + `|rel_corr|` 극단 축을 같이 본다.
- 한 축만 보면 중요한 특성 누락 가능성이 큼.

---

## 10. 나노바나나 도식도용 블록 텍스트 (복붙용)

```text
[Input Layer]
Observed(60x43), Known-Past(60x8), Known-Future(20x8), Asset/Sector IDs

-> [Static Context]
Asset/Sector Embedding + GRN

-> [Variable Selection]
Past VSN: observed+known_past -> selected past representation + past_weights
Future VSN: known_future -> selected future representation + future_weights

-> [Temporal Modeling]
Encoder LSTM (past), Decoder LSTM (future), gated residual + GRN

-> [Interpretable Attention]
Decoder queries past encoder states, attention over 60 past steps

-> [Prediction Head]
Logits(B,20,2), use last step softmax -> p_up

-> [Portfolio Construction]
Cross-sectional ranking, top select_pct, quantile buckets, equal/cap weighting, transaction cost

-> [Interpretation Layer]
past_weight, future_weight, attention
rel_corr/rel_slope: feature versus p_up
ret20_corr: feature versus realized 20D return
pert_eff: perturbation sensitivity
```

---

## 11. 산출물 파일 (리포트 연계)

- 모델 점수: `tft/artifacts/out/<run_name>/score_full.parquet`
- 해석 평균:
  - `interpret/past_vsn_mean.parquet`
  - `interpret/future_vsn_mean.parquet`
  - `interpret/attention_mean.parquet`
- 방향 리포트:
  - `report/dir_all.parquet` (rel + pert + ret20 포함)
  - `report/dir_rel.parquet`
  - `report/dir_pert.parquet`
  - `report/dir_realized.parquet`

