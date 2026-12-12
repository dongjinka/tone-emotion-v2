# tone-emotion v2 설계 (2026-12-12 확정)

이 문서가 v2의 유일한 설계 기준이다. 코드, 설정, 다른 문서가 이 문서와 다르면 이 문서를 따르고, 설계를 바꾸면 12절 변경 이력에 날짜, 이유, 근거를 적는다. 근거 조사는 `docs/research/`에 있다.

## 1. 연구 질문과 가설
- 연구 질문: Speaker-aware Contrastive(SAC) 손실을 CE에 더하면 처음 보는 화자에 대한 음성 감정 분류 성능이 좋아지는가.
- 주 가설 H1: P1(단순 복제 입력)에서 B(CE + SAC)의 화자 단위 5-fold test Macro-F1이 A(CE)보다 높다.
- 보조 질문 Q2: P2(1→3 어댑터 입력)에서도 B가 A보다 높은가.
- 각 조건 안의 B−A만 본다. 입력 조건끼리(P2−P1)는 비교하지 않는다. SupCon 같은 다른 대조 손실은 넣지 않는다.
- v1(저장소 `tone-emotion`, 커밋 `8e09ee3`)은 사전 등록 실험이고 v2는 그 결과를 본 뒤 만든 후속 실험이다. 보고할 때 둘을 구분한다. v1 결과: B−A −0.0114, 95% CI [−0.0224, −0.0006], 개선 미검출.

## 2. 데이터와 분할 (v1에서 가져와 고정)
- CREMA-D 음성 단독 지각 라벨 `VoiceVote`, clip 6,783개, 화자 91명, 6감정(A, D, F, H, N, S). 제외 규칙과 감사는 v1에서 끝났다 (`splits/exclusions_cremad.csv`).
- 분할: 화자 단위 5-fold. fold마다 train, val, test 화자가 겹치지 않고 각 화자는 test에 한 번만 들어간다.
- 아래 파일은 v1에서 그대로 가져왔고 손으로 고치지 않는다. 다시 만들 이유가 생기면 먼저 사용자에게 묻는다.

| 파일 | sha256 |
|---|---|
| `manifests/crema_voice_perceived_manifest.csv` | `150eb5bc5456900c10b213bc622e6c718276de56686ac170cf0d219739be855b` |
| `manifests/folds/fold_0.json` | `2cddc9b957fce431ea182213e9670c601f7d67850c88efb72a92902370d58ae0` |
| `manifests/folds/fold_1.json` | `4aa68c8ae3361d03c678e91f2d5b20bc68affa9d72250d782e5176eba80d441e` |
| `manifests/folds/fold_2.json` | `c39d12607b94c268b97f302ba83d4eaf5999f41d3243b2a576943db24f3b5ee2` |
| `manifests/folds/fold_3.json` | `32da1cd535d89baed969e4bb76c4bae2602c8d3ec597a49788cf19e1a9965c52` |
| `manifests/folds/fold_4.json` | `45db04b589368e97f60129a0230b2376e80e41c60e91445d36d8e23279eec524` |
| `manifests/meld_test_eval_list.csv` | `e7193359bf40260487abdd245eb92b5edda7d8b107696812980023c033d8c112` |
| `outputs/stage1/norm_stats.json` | `70fa1c3e17189737a6781bf7268be612d48092339f9bbc93f30aecf044c7be9e` |

- batch plan: `manifests/batch_plans/`(v1, 45 epoch 분량)의 앞 20 epoch만 쓴다. A와 B가 같은 파일을 읽는다.
- soft label: `manifests/soft_labels.csv`. `../data/CREMA-D/meta/finishedResponses.csv`에서 queryType 1(음성 단독) 행만 골라 clip마다 respEmo 6감정의 비율을 낸다. 행은 모두 센다 (같은 평정자의 반복 응답도 그대로). `scripts/build_soft_labels.py`가 만들고 원본 sha256과 함께 meta를 남긴다. 다수결이 VoiceVote와 다른 clip 수를 meta에 적는다.

## 3. 입력과 모델
- 특징: 16 kHz, log-mel 128 bin, hop 160, 앞에서부터 4.5초(최대 451 프레임). 캐시는 실제 프레임만 담고, fold별 train 통계(실제 프레임만)로 정규화한 뒤 오른쪽을 0으로 채워 128 x 451을 만든다. 보간하지 않는다.
- P1 (주): 1채널을 3채널로 복제해 ResNet18에 넣는다.
- P2 (보조): Conv2d(1→3, 3 x 3, padding 1, bias 있음) 어댑터를 거쳐 넣는다. 초기값은 세 출력 채널 모두 가운데 가중치 1, 나머지 0, bias 0이라 처음 출력이 단순 복제와 같다. A와 B 모두 같은 어댑터를 쓴다.
- 백본: ImageNet 사전학습 ResNet18 (torchvision IMAGENET1K_V1), fc 제거.
- 마스킹 풀링: layer4 출력 [B, 512, 4, 15]에서 시간 축 앞쪽 L = ceil(n_real / 32)칸만, 주파수 축은 4칸 모두 평균해 h [B, 512]를 만든다. n_real은 clip의 실제 프레임 수다. n_real이 451이면 v1의 전역 평균과 같다.
- 분류 헤드: Linear(512, 6). B의 projection head: Linear(512, 256), ReLU, Linear(256, 128), L2 정규화. projection head는 SAC 계산에만 쓰고 추론에 쓰지 않는다.
- Speaker ID는 batch 구성과 SAC mask에만 쓰고 모델 입력에 넣지 않는다.

## 4. 손실
- A: soft target CE. L_CE = −(1/B) Σ_i Σ_c q_ic log p_ic. q는 2절의 soft label.
- B: L_CE + λ x L_SAC, λ 0.1 상수.
- SAC 정의 (v1과 같고 바꾸지 않는다): positive는 다른 화자의 같은 감정, negative는 같은 화자의 다른 감정, 나머지 쌍과 자기 자신은 분모에서 뺀다. τ 0.1, logit = z zᵀ / τ, 손실에 τ를 다시 곱하지 않는다. SAC의 감정은 VoiceVote 다수결 라벨이다. 구현은 `src/losses.py`.
- batch는 화자 6명 x 감정 4개, 칸마다 clip 1개라 anchor마다 positive 5개, negative 3개다.

## 5. 학습
- optimizer: AdamW, 백본(P2의 어댑터 포함) lr 1e-4, 분류 헤드와 projection head lr 1e-3, weight decay 1e-4. FP32.
- 학습률 일정: step 단위. 처음 2 epoch 동안 (s+1)/W로 선형 증가(W = 2 x epoch당 step 수), 이후 남은 18 epoch 동안 cosine으로 0까지. 두 파라미터 그룹에 같은 배율.
- epoch 20. early stopping 없음. BatchNorm은 train 모드. 백본 고정 단계는 두지 않는다.
- SpecAugment (학습에만): 정규화한 입력의 실제 구간에 주파수 마스크 2개(각 폭 0~15 bin 균등), 시간 마스크 2개(각 폭 0~min(40, floor(0.2 x n_real)) 프레임 균등, 시작은 실제 구간 안), 마스크 값 0. 난수는 (seed, fold, epoch, step)에서 만든 전용 생성기로 뽑아 A와 B가 같은 batch에서 같은 마스크를 받고 전역 난수 상태를 건드리지 않는다.
- seed: 2026, 2027, 2028. fold 5개. 조건마다 30회(5 x 3 x A, B).
- 같은 seed와 fold에서 A와 B는 백본, 분류 헤드, 어댑터 초기값, batch 순서, SpecAugment 마스크가 같다.

## 6. 체크포인트
- 같은 fold의 val Macro-F1(VoiceVote 라벨)이 가장 높은 epoch의 가중치를 쓴다. 동률이면 앞 epoch.
- test 화자와 MELD는 학습과 선택에 쓰지 않는다.

## 7. 진단 기록 (판정과 선택에 쓰지 않는다)
- B의 epoch별 train 값: SAC 평균, 포화 anchor 비율(anchor 손실이 ln|P(i)| + 0.01보다 작은 비율), positive와 negative 쌍의 평균 cosine.
- B의 epoch별 val 값: val 화자로 학습과 같은 규칙(화자 6명 x 감정 4개)의 고정 batch를 run마다 한 번 만들어, 기울기 없이 같은 세 값을 낸다.
- 모든 run의 epoch별 val soft CE와 hard CE.
- 화자 ID probe (test 평가가 끝난 뒤 `scripts/speaker_probe.py`로 돌린다): run마다 best 체크포인트로 그 fold val 화자의 clip 전부에서 h [512]를 val 평가와 같은 입력(fold train 통계로 정규화, 증강 없음, n_real 마스킹 풀링, eval 모드)으로 낸다. 문장 코드 12개를 알파벳 순으로 정렬해 짝수 위치(0, 2, ..., 10)와 홀수 위치의 문장으로 val clip을 반씩 나누고, StandardScaler와 LogisticRegression(C 1.0, max_iter 2000, random_state 0, 다중 클래스 기본값)으로 한쪽 반에서 speaker_id를 학습해 다른 반의 정확도를 낸다. 두 방향의 평균이 probe 정확도이고 chance는 1 / val 화자 수다. (seed, 모델)별 fold 평균, seed별 B−A와 그 seed 평균, (fold, seed)별 짝 B−A의 평균과 최솟값, 최댓값을 기록한다. B의 정확도가 낮으면 이 probe로 읽히는 화자 정보가 B의 특징에 적다는 뜻이다. 판정과 선택에 쓰지 않고 숫자 밖의 주장은 하지 않는다.

## 8. 평가와 판정
| 평가 | 내용 | 비중 |
|---|---|---|
| CREMA-D 화자 5-fold test | fold별 best val 체크포인트로 test 화자를 예측해 합친 OOF Macro-F1의 B−A, seed 3개 평균, 화자 cluster bootstrap 10,000회(seed 2026) 95% CI | P1이 주 판정, P2는 보조 |
| CREMA-D 하위 화자 | 화자별 Macro-F1 하위 10%(9명) 평균의 B−A, 같은 bootstrap. 화자별 Macro-F1은 그 화자의 정답에 있는 감정만 평균한다 | 보조 |
| CREMA-D 투표 분포 적합 | soft label과 예측 확률 사이 cross-entropy의 B−A, 같은 bootstrap | 보조 |
| MELD test | 2,294개(surprise 제외 6감정)에 15개 모델을 적용한 Macro-F1의 B−A, 대화 단위 bootstrap | 보조, 도메인 전이로만 해석 |

- 판정: P1 주 지표 CI 하한이 0보다 크면 개선을 검출했다고 본다. 아니면 검출하지 못했다고 그대로 보고한다.
- 평가 라벨은 VoiceVote 다수결이고 test는 정제하지 않는다. MELD 발화는 앞에서부터 4.5초만 쓴다.
- B−A는 성능 차이만 보여 준다. 화자 정보를 줄였다는 주장은 하지 않는다.

## 9. 누수 방지 규칙 (코드로 강제)
- 학습 코드는 test split과 MELD 경로를 읽지 않는다. 인스턴스에서는 본 실행이 모두 끝난 뒤에만 MELD 캐시를 올린다.
- test 예측은 한 조건의 30회가 모두 정상 종료되고 설정이 동결된 뒤에만 만든다.
- 5절과 8절의 값은 v1 곡선과 문헌으로 정했고 v2의 val이나 test 성능으로 고르지 않는다. 결과를 보고 지표나 규칙을 바꾸지 않는다.

## 10. 단계와 관문
| 단계 | 내용 | 통과 조건 |
|---|---|---|
| 0. 입력 대조 | 2절 파일 sha256, manifest와 fold 재검증, soft label 생성 | 값이 모두 같다 |
| 1. 단위 테스트 | soft label, 마스킹 풀링, 어댑터 초기 출력, SpecAugment, 학습률 일정, A와 B 동일성, SAC | `pytest` 전부 통과 |
| 2. CPU smoke | P1, P2의 A와 B를 2 step | 오류 없음, 손실 유한 |
| 3. GPU Pilot | fold 0, seed 2026, P1의 A와 B를 20 epoch 끝까지 | 오류 없음, 손실 유한, train 손실 감소, 체크포인트 재평가 일치, epoch 시간 측정. A와 B의 val 점수는 비교하지 않는다 |
| 4. 본 실행 | P1 30회, 이어서 P2 30회 | 모두 정상 종료 |
| 5. 평가 | 조건별 test 예측과 지표, MELD | 30회 모두 정상일 때만 |

## 11. 하지 않는 것
224 x 224 보간, mixup, tempo와 pitch 변화, 백색잡음, label smoothing, class weight, EMA, λ 일정, τ 변경, SupCon 비교군, 백본 고정 단계, 층별 학습률 세분화, 다른 데이터셋 학습. 이유는 `docs/research/`와 v2 설계안 기록에 있다.

## 12. 변경 이력
| 날짜 | 변경 | 이유 |
|---|---|---|
| 2026-12-12 | v2 설계 확정 | v1 원인 분석(패딩 44%가 풀링에 섞임, 증강 없음, 하드 라벨 암기)과 학습 기법 조사. 사용자 결정: 보간 없이 원본 해상도와 마스킹, 조건별 B−A만, SAC 단독 |
| 2026-12-12 | 하위 화자 지표의 클래스 규칙 명시 | 정답 감정이 6개가 아닌 화자 20명의 상한 왜곡을 막기 위해. test 예측 전 사용자 결정 |
| 2026-12-12 | 화자 ID probe 진단 추가 (7절) | SAC가 특징의 화자 정보를 줄였는지 해석하기 위해. P1 결과를 보기 전 사용자 결정 |
| 2026-12-12 | 13절 E1, E2 추가 | v2 결과 사후 분석에서 데이터 품질과 화자 불이익의 크기를 가려내기 위해. 결과를 본 뒤 정한 탐색 실험이며 사용자 결정 |
| 2026-12-13 | 14절 E3 추가 (백본 2개와 발화 단위 음량 정규화) | `docs/results.md` 9절 사후 진단에서 백본과 녹음 조건(절대 음량)이 점수 수준의 미측정 요인으로 남아서. 결과를 본 뒤 정한 탐색 실험이며 사용자 결정. 값은 실행 전에 이 절에 고정한다 |

## 13. 추가 실험 E1, E2 (v2 결과를 본 뒤 설계, 탐색으로 보고)
v2 결과와 `docs/results.md` 7절의 사후 분석을 본 뒤 정했다. 1절의 판정을 바꾸지 않고, 두 실험의 결과는 탐색으로 보고한다. 아래 정의는 두 실험의 결과가 나오기 전에 고정했다. 값을 결과를 보고 바꾸지 않는다.

### 13.1 E1. 처음 보는 화자의 불이익 측정 (A만)
- 질문: CREMA-D에서 같은 문장을 평가할 때, 학습에 나온 화자보다 처음 보는 화자에서 성능이 얼마나 떨어지는가. 떨어지는 정도가 작으면 이 데이터에서는 화자 강건성 방법이 얻을 여지가 작다.
- 평가 문장: 문장 코드 12개를 알파벳 순으로 정렬해 위치 2, 6, 10(`IOM`, `IWW`, `TSI`)을 평가 문장으로 뺀다(clip 1,492개). 나머지 9문장(clip 5,291개)만 학습과 val에 쓴다.
- 분할: v2의 fold를 그대로 쓴다. fold마다 학습은 train 화자의 9문장, val은 val 화자의 9문장이다. 평가는 두 집합이다. seen은 train 화자의 평가 문장, unseen은 test 화자의 평가 문장이다. 두 집합 모두 학습과 선택에 쓰지 않는다.
- 학습: P1, 모델 A만, 5절의 설정 그대로(soft CE, SpecAugment, 20 epoch, seed 2026, 2027, 2028). batch plan과 정규화 통계는 E1의 학습 clip으로 새로 만들고, 규칙과 seed는 v2와 같다. 체크포인트는 val Macro-F1 최고 epoch다.
- 지표: seen과 unseen 각각 fold 5개의 예측을 합친 Macro-F1(VoiceVote 정답), seed 3개 평균. 불이익 = seen − unseen. CI는 화자 bootstrap 10,000회(seed 2026)로, 한 번 뽑은 화자 표본을 두 집합에 함께 적용한다(seen에서는 그 화자가 train이었던 fold의 예측을 모두 쓴다). 불이익의 CI 하한이 0보다 크면 처음 보는 화자의 불이익이 있다고 본다. 크기는 v2의 B−A와 나란히 보고한다.
- 해석 주의: seen 화자는 학습에서 같은 화자의 다른 문장을 본 것이다. 평가 문장 자체는 어느 화자로도 학습하지 않았다.

### 13.2 E2. RAVDESS zero-shot 평가 (학습 없음)
- 질문: 라벨이 깨끗한(배우의 의도 감정, 원 논문의 지각 검증을 거친) 다른 코퍼스의 처음 보는 배우 24명에서 B가 A보다 나은가.
- 데이터: `../data/RAVDESS` 음성 단독 발화 1,440개(배우 24명, 48 kHz). 의도 감정을 정답으로 쓰고 6감정으로 대응시킨다(angry A, disgust D, fearful F, happy H, neutral N, sad S). calm과 surprised는 뺀다. 남는 clip은 1,056개다.
- 전처리: MELD와 같다. 16 kHz로 바꾸고 앞에서부터 4.5초, 무음 자르기 없음. 정규화는 각 모델이 학습한 fold의 train 통계다.
- 모델: v2 본 실행의 best 체크포인트 60개(P1, P2 x A, B x fold 5개 x seed 3개)를 그대로 쓴다. 다시 학습하지 않는다.
- 지표: 8절의 MELD와 같은 방식(15개 모델을 각각 적용한 Macro-F1, seed 평균, B−A)이고 bootstrap 단위는 배우(10,000회, seed 2026)다. P1이 중심이고 P2는 보조다. 보조로 강한 강도(intensity 02) clip과 neutral만 쓴 부분집합도 낸다.
- RAVDESS로는 아무것도 고르지 않는다.

## 14. 추가 실험 E3 (v2, E1, E2 결과를 본 뒤 설계, 탐색으로 보고)
`docs/results.md` 9절의 사후 진단을 본 뒤 정했다. 1절의 판정을 바꾸지 않고, 세 실험의 결과는 모두 탐색으로 보고한다. 좋게 나온 실험만 고르지 않는다. 아래 값은 실행 전에 고정했고 val, test, MELD, RAVDESS 결과를 보고 바꾸지 않는다.

### 14.1 질문
- 백본의 사전학습 데이터가 음성에 가까울수록(이미지 ResNet18, 일반 오디오 AST, 음성 WavLM) CREMA-D 점수와 다른 코퍼스로의 전이가 좋아지는가.
- 더 강한 백본이나 음량 정규화를 써도 B와 A의 차이는 여전히 작은가. 연구 질문(1절)은 그대로이고 A와 B는 같은 백본과 입력을 쓴다.
- 절대 음량을 없앤 입력(발화 단위 음량 정규화)이 RAVDESS와 MELD로의 전이를 바꾸는가.

### 14.2 공통 (세 실험 모두)
- 데이터, fold, soft label, batch plan, sampler, 손실(soft CE, B는 λ 0.1, τ 0.1 SAC), 체크포인트 규칙(6절)은 v2와 같다.
- seed는 2026 하나, fold 5개, A와 B. 실험마다 10회. FP32.
- optimizer AdamW, weight decay 1e-4, 분류 헤드와 projection head lr 1e-3, 일정은 5절의 warmup 2 epoch 뒤 cosine, epoch 20. 백본 lr은 실험마다 아래 값이다.
- 분류 헤드는 Linear(d, 6), B의 projection head는 Linear(d, 256), ReLU, Linear(256, 128), L2 정규화. d는 백본 출력 차원이다.
- 평가: CREMA-D OOF Macro-F1(VoiceVote 정답), B−A와 화자 bootstrap 95% CI(10,000회, seed 2026), 8절과 13.2절 방식의 MELD와 RAVDESS zero-shot Macro-F1(A, B, B−A). 비교 기준은 v2 P1의 seed 2026 실행이다. 백본끼리의 차이는 seed 하나라 기술 통계로만 적는다.

### 14.3 E3-W. WavLM base plus
- 가중치: Hugging Face `microsoft/wavlm-base-plus`, revision `4c66d4806a428f2e922ccfa1a962776e232d487b`, `pytorch_model.bin` sha256 `3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51`. 사전학습 데이터는 음성 94k 시간이다.
- 입력: 16 kHz 파형, 앞에서부터 4.5초(최대 72,000 샘플). 모델의 preprocessor 설정(`do_normalize: false`)대로 파형을 정규화하지 않는다. batch 안에서 오른쪽을 0으로 채우고 attention mask를 준다.
- 모델: CNN 특징 추출기는 고정하고 Transformer 12층을 학습한다. CNN의 첫 GroupNorm이 패딩까지 포함해 정규화하므로, CNN 특징 추출은 clip마다 패딩 없이 따로 하고 그 출력을 batch로 모아 Transformer에 attention mask와 함께 넣는다. 이렇게 하면 결과가 batch 구성에 따라 달라지지 않는다. 마지막 층 출력을 실제 프레임만 평균해 h(d = 768)를 만든다. 사전학습 설정의 학습 중 시간 마스킹(mask_time_prob 0.05, 길이 10)과 layerdrop 0.05를 그대로 쓰고 log-mel SpecAugment는 쓰지 않는다.
- 백본 lr 5e-5.

### 14.4 E3-T. AST (Audio Spectrogram Transformer)
- 가중치: Hugging Face `MIT/ast-finetuned-audioset-10-10-0.4593`, revision `f826b80d28226b62986cc218e5cec390b1096902`, `model.safetensors` sha256 `ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d`. ImageNet ViT(DeiT)에서 출발해 AudioSet으로 학습한 모델이다. AudioSet 분류 헤드는 버린다.
- 입력: 모델의 preprocessor 설정대로 Kaldi 방식 fbank 128 bin(창 25 ms, 이동 10 ms)을 앞에서부터 4.5초 파형에서 만들고, 512 프레임까지 0으로 채운 뒤 평균 −4.2677393, 표준편차 4.5689974로 (x − 평균) / (2 x 표준편차) 정규화한다. 512 프레임은 원 논문 코드의 ESC-50 설정 길이다.
- 위치 임베딩: 사전학습 길이(1,024 프레임, 시간 패치 101개)를 원 논문 코드와 같이 시간 축 가운데에서 잘라 512 프레임(시간 패치 50개)에 맞춘다.
- 모델: 12층 전체를 학습한다. h(d = 768)는 cls와 distillation 토큰 출력의 평균이다.
- 증강: 5절의 SpecAugment를 정규화한 fbank의 실제 프레임 구간에 같은 값으로 쓴다.
- 백본 lr 1e-5 (원 논문 코드의 ESC-50 설정).
- GPU 메모리가 모자라면 gradient checkpointing을 켠다. 계산 결과는 바뀌지 않는다.

### 14.5 E3-L. 발화 단위 음량 정규화 (ResNet18 P1)
- v2 P1과 같고 입력 정규화만 다르다. 각 clip의 log-mel 실제 프레임에서 바닥값(−100 dB)이 아닌 bin만으로 평균 m을 구하고, 실제 프레임의 모든 bin에서 m을 빼 절대 음량을 없앤다. 그다음 fold train clip의 이 값으로 다시 계산한 전역 평균과 표준편차로 3절과 같이 정규화한다. 바닥값이 아닌 bin이 하나도 없는 clip은 m = 0으로 둔다.
- MELD와 RAVDESS에도 같은 규칙을 쓴다.
- 이 정규화를 쓰면 음량 증강은 효과가 없어 넣지 않는다. 잡음 증강은 캐시가 log-mel뿐이고 잡음 코퍼스가 없어 넣지 않는다.

### 14.6 구현에서 정한 것 (실행 전, 결과를 보기 전)
- 공통: 실행 seed가 하나라 설정 `training.seeds`는 [2026]이다. 쌍당 시간 상한은 E3-L 1,800초(v2와 같음), E3-W 3,600초, E3-T 7,200초다. 시간 상한은 운영 값이며 결과에 영향이 없다.
- E3-W: 사전학습 설정의 dropout(hidden, attention, feature projection 0.1)을 그대로 둔다. 고정한 config.json 값과 다르면 학습을 멈춘다. 학습 중 시간 마스크는 HF 함수를 쓰되 (seed, fold, epoch, step)에서 만든 seed로 뽑아 A와 B가 같은 마스크를 받는다. 학습하는 파라미터는 Transformer, 위치 conv, feature projection, masked_spec_embed다.
- E3-T: fbank는 transformers의 NumPy 경로로 만든다. torchaudio 2.11의 Kaldi fbank와 clip 20개를 비교한 최대 차이는 1.14e-3(log 값), 정규화 뒤 1.25e-4다. 128 bin 가운데 bin 3은 필터가 FFT 칸 사이에 끼어 늘 바닥값이며 torchaudio도 같다. attention은 결정성을 위해 eager 구현을 쓴다. 정규화는 fold 통계가 아니라 AudioSet 상수다.
- E3-L: 바닥값 판정 허용 오차는 1e-6 dB이고 계산은 float64다. 통계 파일에 정규화 규칙의 sha256을 남겨 v2 통계와 섞이지 않게 한다.
- E3-W, E3-T 공통 (E3-W 첫 실행이 학습 전에 멈춘 뒤, 두 실험의 결과를 보기 전에 정함): 사전학습 모델은 `use_kernels=False`로 읽는다. transformers 5.27.1은 kernels 패키지가 있으면 이 값을 켜고, GPU에서 `model.train()` 때 Hub의 `kernels-community/activation`을 받아 GELU를 바꿔 끼우려 한다. 오프라인이라 A와 B가 첫 step 전에 끝났다. 고정하지 않은 외부 코드를 받지 않고 Mac에서 시험한 PyTorch 연산 그대로 학습하려고 끈다 (커밋 `54b6492`). E3-L은 transformers를 쓰지 않아 영향이 없다.

