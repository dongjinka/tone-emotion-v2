# tone-emotion-v2 작업 지침

## 프로젝트
딥러닝응용 기말 프로젝트(발표 2026-12-16). 연구 질문: Speaker-aware Contrastive(SAC) 손실을 CE에 더하면 처음 보는 화자에 대한 음성 감정 분류가 좋아지는가. 모델 A(soft CE)와 B(soft CE + 0.1 x SAC)를 CREMA-D 화자 단위 5-fold로 학습하고 비교한다. 입력 조건은 P1(채널 복제, 주)과 P2(1→3 어댑터, 보조)다. MELD는 fine-tuning 없는 보조 평가다.

## 기준 문서
| 문서 | 내용 |
|---|---|
| `docs/design.md` | 유일한 설계 기준. 값, 평가, 누수 방지, 단계와 관문, 변경 이력 |
| `docs/runbook.md` | 로컬 점검과 vast.ai 실행 절차, 명령 |
| `docs/work-log.md` | 실행 기록과 결정 기록 |
| `docs/research/` | 근거 조사 보고서 |

코드나 다른 문서가 `docs/design.md`와 다르면 `docs/design.md`를 따른다.

## 규칙
1. 설계를 임의로 바꾸지 않는다. 바꿔야 하면 문제, 영향, 대안, 권고를 먼저 사용자에게 보고하고, 승인되면 `docs/design.md` 12절에 이유와 함께 적는다.
2. test로는 아무것도 고르지 않는다. 체크포인트는 같은 fold의 val Macro-F1로만 고른다. 값은 학습 전에 고정하고 val이나 test 성능으로 고르지 않는다. MELD로는 학습하지 않는다.
3. 단계 관문(`docs/design.md` 10절)을 순서대로 통과한다.
4. 원본 데이터(`../data`)는 읽기만 한다.
5. `manifests/`, `splits/`, `outputs/stage1/`의 고정 파일은 손으로 고치지 않는다. 생성 스크립트는 기본이 검증 모드이고 `--write`는 파일이 없을 때만 쓴다.
6. A와 B는 손실과 B의 projection head만 다르다. Speaker ID는 batch 구성과 SAC mask에만 쓴다.
7. 이 Mac에서는 학습하지 않는다(CPU smoke와 테스트만, 스레드 1개). 학습은 vast.ai에서 한다. 인스턴스 대여와 삭제는 사용자 승인 뒤에 하고, 크레딧 충전은 사용자가 한다.
8. 값은 `configs/`에 둔다. 실행마다 config 사본, 커밋 해시, seed, 패키지 버전, 지표를 남긴다.
9. 결과를 만들려고 데이터나 평가 절차를 바꾸지 않는다. 개선을 검출하지 못하면 그대로 보고한다.
10. 비밀 정보(API 키, SSH 키, 토큰)를 출력, 문서, 커밋에 남기지 않는다. 기존 실행 기록, 로그, 체크포인트를 덮어쓰지 않는다.

## 커밋
- `type: 한국어 설명` 형식(feat, fix, docs, test, refactor, chore). Claude 트레일러를 넣지 않는다. 한 커밋에 한 가지 변경.
- 공개 저장소이므로 커밋 이메일은 GitHub noreply 주소를 쓴다.

## 문서와 응답
- 응답은 한국어로 간단명료하게. 한국어 문서에는 가운뎃점과 줄표를 쓰지 않는다.

## 명령
모든 명령은 저장소 루트에서 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run ...`으로 실행한다. 단계별 명령은 `docs/runbook.md`에 있다. 데이터 경로 기본값은 `../data`(`DATA_ROOT`), log-mel 캐시는 `LOGMEL_CACHE_DIR`로 지정한다.
