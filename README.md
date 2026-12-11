# tone-emotion-v2

음성 감정 인식에서 Speaker-aware Contrastive(SAC) 손실이 처음 보는 화자에 대한 성능을 높이는지 검증하는 딥러닝응용 기말 프로젝트의 두 번째 실험이다.

- 데이터: CREMA-D 음성 단독 지각 라벨(VoiceVote), clip 6,783개, 화자 91명, 화자 단위 5-fold. MELD test는 fine-tuning 없는 보조 평가.
- 모델: ImageNet 사전학습 ResNet18, log-mel 128 x 451(보간 없음, 패딩 마스킹 풀링). A는 soft label CE, B는 CE + 0.1 x SAC.
- 입력 조건: P1 채널 복제(주), P2 1→3 어댑터(보조). 조건마다 5 fold x 3 seed x A, B.
- 설계: `docs/design.md`. 실행 절차: `docs/runbook.md`. 기록: `docs/work-log.md`.

원본 오디오와 캐시는 저장소에 넣지 않는다. CREMA-D와 MELD는 각 배포처에서 받는다.
