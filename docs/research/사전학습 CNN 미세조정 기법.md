# 단계적 동결보다 warmup과 증강이 미세조정을 지킨다

이 설정에서 가장 근거가 탄탄하고 싸게 넣을 수 있는 조합은 처음부터 백본 전체를 풀어 학습하고, 짧은 선형 warmup 뒤 cosine으로 줄이며, 실제 구간에만 거는 SpecAugment와 VoiceVote 투표 분포 soft label을 A와 B에 똑같이 더하는 것이다. 사용자가 제안한 "백본을 고정하고 어댑터와 헤드를 아주 작은 학습률로 먼저 학습한 뒤 loss가 줄면 전체를 푸는" 방식은 문헌과 어긋난다. 가장 가까운 근거인 LP-FT(Kumar et al., ICLR 2022)는 고정 단계에서 오히려 큰 학습률(0.01~0.1)로 헤드를 맞추고 전체 미세조정 단계에서 더 작은 학습률(1e-5~1e-4)을 쓴다. LP-FT의 전제인 "사전학습 특징이 좋다"도 SER에서는 약하다. PANNs의 RAVDESS 실험에서 고정 특징은 0.397, 전체 미세조정은 0.721이었다. 확인한 오디오와 SER 논문(PSLA, AST, Palanisamy, PANNs, Zhang 2018)은 모두 처음부터 전체를 학습했다. "loss가 줄면 푼다"는 조건은 A와 B의 loss가 달라 전환 시점이 갈라지므로 "A와 B는 손실과 B의 projection head만 다르다"는 규칙을 깬다. CE와 SAC 동시 학습의 문제는 λ나 τ 스케줄이 아니라 학습 화자에서 SAC가 너무 쉽게 풀리는 포화(v1에서 epoch 30 무렵 ln 5)이고, 손실 정의를 지키면서 쓸 수 있는 처방은 증강과 포화 진단 기록뿐이다.

## 제안한 단계적 동결은 LP-FT와 학습률 방향이 반대다
- LP-FT는 무작위 헤드가 학습되는 동안 큰 gradient가 백본 특징을 왜곡한다는 데서 출발한다. 10개 분포 이동 데이터셋 평균에서 ID 정확도 FT 85.1, LP 82.9, LP-FT 85.7, OOD 정확도 FT 59.3, LP 66.2, LP-FT 68.9였다 ([Kumar et al. 2022](https://arxiv.org/pdf/2202.10054)). 처음 보는 화자 평가는 일종의 분포 이동이라 관련이 있다.
- 그러나 레시피는 제안과 방향이 다르다. ImageNet 실험의 LP 단계는 큰 학습률 {0.01, 0.03, 0.1}로 5 epoch, FT 단계는 {1e-5, 3e-5, 1e-4}로 일반 FT보다 낮췄다. 고정 단계에 아주 작은 학습률을 쓰면 헤드가 덜 맞춰진 채 전체 단계로 넘어가 LP-FT가 막으려던 왜곡이 남는다.
- 전제도 약하다. 특징이 나쁜 MoCo-v1에서는 FT가 LP보다 나았고, FMoW ID에서는 FT 56.5, LP-FT 51.8이었다. PANNs의 RAVDESS에서는 고정 후 FC 1층 0.397, 전체 미세조정 0.721, 처음부터 학습 0.692였다 ([Kong et al. 2020](https://arxiv.org/abs/1912.10211)). ImageNet AlexNet을 log-mel에 미세조정한 Zhang et al.은 화자 독립 정확도가 EMO-DB 72.35에서 82.65, eNTERFACE05 51.33에서 72.80으로 올랐다 ([Zhang et al. 2018](https://idm.pku.edu.cn/__local/6/7B/03/24CB12B830E14EAED840DAB3DDC_6FF3FA85_12EB32.pdf?e=.pdf)).
- Ren et al.은 헤드를 수렴까지 probing하면 특징이 거의 바뀌지 않고, 안 하면 왜곡된다며 중간 길이를 권하지만 그 길이를 val로 골랐다 ([Ren et al. 2023](https://arxiv.org/abs/2302.05779)). 이 프로젝트는 val로 epoch를 고르지 않으므로 가져올 수 없다.
- ULMFiT ablation에서 점진적 unfreezing 단독은 전체 미세조정과 거의 같았고(IMDb, TREC-6, AG 오류율 6.37, 6.86, 5.81 대 6.87, 6.86, 5.81), 이득은 층별 학습률과 slanted triangular 학습률(5.00, 5.69, 5.38)에서 나왔다. 마지막 층만 학습하면 TREC-6 16.09로 underfit했다 ([Howard & Ruder 2018](https://arxiv.org/pdf/1801.06146)).
- 어댑터를 따로 먼저 학습해야 한다는 직접 증거는 없다. PSLA는 첫 conv를 1채널로 바꿔 무작위 초기화하고도 별도 단계 없이 함께 학습했고 balanced AudioSet에서 ImageNet 초기화로 51.9% 상대 개선을 얻었다 ([Gong et al. 2021, PSLA](https://arxiv.org/abs/2102.01243)). AST도 patch embedding의 3채널 가중치를 합쳤을 뿐 별도 단계가 없다 ([Gong et al. 2021, AST](https://arxiv.org/pdf/2104.01778)). 항등 초기화 어댑터는 step 0에서 복제와 출력이 같아 초기 왜곡을 만들지 않는다.
- 그래도 단계를 쓰려면 고정 단계를 epoch 수로 미리 정하고(예: 1 epoch), 헤드 lr은 1e-3 이상, 백본 BN은 eval 모드(PyTorch에서 requires_grad=False만으로는 running 통계가 갱신된다), 전체 단계 시작에서 warmup을 다시 하고, A와 B에 똑같이 적용해야 한다. 구현 비용은 반나절 이상이고 효과의 상당 부분을 warmup이 대신한다.

## 오디오 미세조정 레시피는 처음부터 풀고 warmup과 증강으로 버틴다
- 공통 레시피: 작은 백본 학습률(1e-4 이하), 짧은 선형 warmup, 강한 증강, 짧은 학습 또는 학습률 감소. PSLA는 처음 1,000 iteration 선형 warmup을 썼다 ([PSLA](https://arxiv.org/abs/2102.01243)). AST ESC-50 공개 레시피는 ImageNet만 사전학습한 경우 lr 1e-4, 25 epoch, 5 epoch 뒤부터 epoch마다 0.85배 감소 ([AST run_esc.sh](https://raw.githubusercontent.com/YuanGongND/ast/master/egs/esc50/run_esc.sh)).
- Palanisamy et al.은 ImageNet DenseNet 전체 미세조정으로 ESC-50 91.16%를 얻었다. 앞 두 블록을 고정하면 2~3%, Block3까지 고정하면 약 10% 떨어졌다 ([Palanisamy et al. 2020](https://arxiv.org/abs/2007.11154)).
- warmup 단독 ablation은 찾지 못해 근거 강도는 "관행으로 일관됨" 수준이다. fold당 epoch 약 196 step 기준으로 PSLA의 1,000 iteration은 약 5 epoch, ULMFiT cut_frac 0.1은 20 epoch 일정에서 2 epoch다. 권장값은 2 epoch(약 390 step) step 단위 선형 증가 뒤 cosine, 두 파라미터 그룹에 같은 배율.
- epoch 20은 AST(25)와 PSLA(FSD50K 40) 범위의 아래쪽이다. 근거를 외부 레시피로 함께 기록하는 편이 안전하다.
- BatchNorm은 train 모드 유지가 오디오 관행이다. 분류 미세조정에서 momentum 0.9 이상이면 유의한 차이가 없었다 ([Li et al. 2020](https://arxiv.org/abs/2002.11770)). frozen BN은 배치가 매우 작은 검출 미세조정의 관행이었다 ([He et al. 2019](https://arxiv.org/abs/1811.08883)).

## 규제와 증강 가운데 A와 B에 대칭으로 들어가는 것
- SpecAugment: PSLA에서 마스킹을 빼면 FSD50K mAP 0.5671에서 0.5617, balanced AudioSet 0.3280에서 0.3154로 떨어졌다 ([PSLA](https://ar5iv.labs.arxiv.org/html/2102.01243)). CREMA-D에서 처음부터 학습한 소형 모델은 증강 없음과 같았다(Gated-CNN UAR 0.64 대 0.64, [Shankar et al. 2022](https://arxiv.org/pdf/2211.05047)). 권장값: 주파수 2개 x 0~15 bin, 시간 2개 x 0~40 frame(실제 구간 안, 유효 길이 20% 이하), 값 0, A와 B가 같은 마스크.
- soft label: Chou & Lee의 IEMOCAP에서 다수결 UAR 57.45%, soft 57.12%로 비슷했지만 soft는 모호한 발화를 포함해 5,531개 대신 7,774개를 썼다 ([Chou & Lee 2019](https://biic.ee.nthu.edu.tw/archive/doc/research/Every%20Rating%20Matters%20Joint%20Learning%20of%20Subjective%20Labels%20and%20Individual%20Annotators%20for%20Speech%20Emotion%20Classification.pdf)). 2026 Emozionalmente 연구도 top-1은 크게 바뀌지 않고 확률이 청취자 선택에 더 잘 맞는다고 했다 ([Giordano et al. 2026](https://arxiv.org/abs/2610.26446)). CE 항에만 쓰고 SAC mask와 평가 라벨은 하드 VoiceVote 유지.
- label smoothing은 soft label과 겹쳐 쓰지 않는다. EMA는 대칭이고 싸지만 근거가 약하다(PSLA 가중치 평균 AudioSet +0.3~0.4%p, FSD50K 부호 불분명).
- 빼는 것: mixup(PSLA에서 빼면 0.5671에서 0.5164로 가장 큰 증강 효과지만 감정과 화자가 섞여 SAC positive 정의가 깨진다), tempo 0.9/1.1(CREMA-D UAR 0.64에서 0.66, Bi-LSTM 0.61에서 0.66이지만 waveform 단계라 캐시 재생성 필요, IEMOCAP Transformer는 0.59에서 0.55로 하락), 백색잡음(CREMA-D MLP-mixer 0.53에서 0.49~0.50), pitch shift(F0 단서 변경), 균형 batch 위 class weight(PSLA에서 balanced sampling 단독은 0.3939에서 0.3721), dropout과 weight decay 상향과 stochastic depth(SER ablation 없음).

## SAC 포화는 스케줄이 아니라 너무 쉬운 batch에서 온다
- CE와 대조 손실 공개 레시피는 모두 상수 가중치다. SER에서 Wang et al.은 λ 0.1, τ 0.07, batch 12로 UA 71.84에서 74.45 ([Wang et al. 2023](https://www.isca-archive.org/interspeech_2023/wang23q_interspeech.html)). NLP Gunel et al.은 λ 0.9, τ 0.3 ([Gunel et al. 2021](https://arxiv.org/abs/2011.01403)). λ ramp는 DANN과 temporal ensembling에서 온 다른 목적의 장치이고 B에만 해당하는 변경이라 권하지 않는다.
- SupCon은 gradient가 1/τ에 비례해 손실에 τ를 곱했다 ([Khosla et al. 2020](https://arxiv.org/abs/2004.11362)). 이 저장소의 `src/losses.py`는 곱하지 않아 같은 λ라도 SAC gradient가 약 10배 크다. 고정 설계라 바꾸지 않고 문헌과 비교할 때 적는다. τ 0.1에서 logit 범위가 ±10이라 negative가 밀려나면 손실이 ln|P(i)| = ln 5에서 평평해진다.
- positive 5개는 SupCon ablation에서 이득이 거의 포화된 구간(1개 69.3%, 5개 78.0%, 상한 없음 78.5%)이다. 문제는 negative가 같은 화자 3개뿐이라 학습 화자별 특징을 외우면 풀린다는 점이다. batch plan은 epoch마다 따로 만든 고정 파일이라 batch 재구성 조건은 이미 갖춰져 있다. B의 분류기는 head 이전 512차원을 읽으므로 SAC가 head 공간에서만 풀릴 수 있다(v1 epoch 1 head gradient norm 0.026, 분류기 5.29, 백본 13.9).
- 진단 기록: epoch마다 val 화자 batch의 SAC(gradient 없음), ln|P(i)| 근처 anchor 비율, positive와 negative 평균 cosine. 선행 연구는 val과 test 차이(Tu et al. 2019: SER만 val 57.0, test 53.9, adversarial 56.6, 56.5)와 화자 ID probe(Gat et al. 2022: 60.7%에서 45.9%)로 화자 정보를 진단했다.

## 기법별 판정과 최종 조합
| 기법 | 근거 강도 | A와 B 대칭 | 구현 비용 | 권장 | 권장 값 |
|---|---|---|---|---|---|
| 처음부터 전체 미세조정 | 중 | 예 | 없음 | 채택 | 백본 1e-4, 헤드 1e-3 |
| 선형 warmup 뒤 cosine | 중 (관행) | 예 | 매우 낮음 | 채택 | 2 epoch step 단위 선형 증가 |
| 제안한 단계적 동결 (작은 lr, loss 기준 전환) | 약, 방향 반대 | 아니오 | 중간 | 비채택 | 없음 |
| LP-FT식 짧은 헤드 선학습 | 중 (비전 OOD), SER 전제 약함 | 예 (epoch 고정 시) | 중간 | 보류 | 쓴다면 1 epoch, 헤드 1e-3, BN eval |
| 어댑터 별도 선학습 | 없음 | 예 | 중간 | 비채택 | 항등 초기화, 함께 학습 |
| 층별 학습률 세분화 | 약 | 예 | 낮음 | 보류 | 두 그룹 유지 |
| BN train 모드 | 중 | 예 | 없음 | 채택 | 기본 momentum |
| SpecAugment (실제 구간) | 중 | 예 | 낮음 | 채택 | 주파수 2 x 0~15, 시간 2 x 0~40 (20% 이하) |
| soft label (CE 항) | 중 | 예 | 낮음 | 채택 | 음성 단독 투표 비율 |
| label smoothing | 약 | 예 | 매우 낮음 | 비채택 (중복) | 없음 |
| EMA | 약 | 예 | 낮음 | 선택 | decay 0.999, BN buffer 포함 |
| dropout, weight decay 상향, stochastic depth | 약 | 예 | 낮음 | 보류 | 현재 값 |
| mixup | 강 (오디오 태깅) | 아니오 | 중간 | 비채택 | 없음 |
| tempo 0.9/1.1 | 중 (CREMA-D) | 예 | 높음 | 보류 | 다음 버전 |
| 백색잡음, pitch shift | 약 또는 부정 | 예 | 중간 | 비채택 | 없음 |
| class weight | 약 | 예 | 매우 낮음 | 비채택 | 없음 |
| λ ramp | 약 | 아니오 | 낮음 | 비채택 | λ 0.1 상수 |
| τ 변경, 손실에 τ 곱하기 | 중 | 아니오 (처치 변경) | 낮음 | 비채택 | 현재 구현 유지 |
| SAC 포화 진단 기록 | 약 | 해당 없음 | 낮음 | 채택 | val SAC, 포화 비율, 평균 cosine |
| epoch 수 | 중 | 예 | 없음 | 채택 | 20 |

최종 권장 조합: ImageNet ResNet18 처음부터 전체 미세조정, 128 x 451 log-mel(보간 없음)과 layer4 마스킹 풀링, 어댑터 쌍은 항등 초기화 어댑터를 백본 학습률로 함께 학습, AdamW(백본 1e-4, 헤드 1e-3, weight decay 1e-4)에 2 epoch 선형 warmup 뒤 cosine, 20 epoch, BN train 모드, 실제 구간 SpecAugment와 CE 항 soft label. SAC는 λ 0.1 상수, τ 0.1, 하드 라벨 mask, 기존 projection head 그대로에 포화 진단 기록을 더한다.

## 결론
"사전학습 특징을 보호하려면 먼저 얼려라"는 특징이 과제에 이미 좋을 때만 성립하고, ImageNet 특징을 감정 음성에 옮기는 설정에서는 전제가 약하다. 단계를 나누기보다 첫 몇백 step의 학습률을 낮추고(warmup) 같은 clip이 매번 다르게 보이게 하는 것(증강, soft label)이 같은 목적을 더 직접 달성한다. 이 처방들은 암기를 늦출 뿐 없앤다는 근거는 없으므로 같은 fold val Macro-F1로 체크포인트를 고르는 장치가 마지막 방어선이다. 손실 정의, λ, τ, batch를 고정하면 SAC 포화를 늦출 수단은 증강뿐이라 v2에서도 B−A가 0을 넘지 못할 가능성이 작지 않다. 그 경우 val SAC와 포화 비율 기록이 "SAC가 학습 화자에서 화자별 암기로 풀려 처음 보는 화자로 옮겨 가지 않았다"는 해석의 근거가 된다.
