# KSTT 간단한 실험 계획

2026-12-07 작성, 2026-12-09 run `full`(6,000 발화) 결과 반영, 2026-12-18 스트리밍 경로 2개(s.azure-transcribe-streaming, s.mai-sdk) 추가와 s.llm-speech 재측정, 10개 경로 결과 반영. 운영 시스템이 아니라 한 번 돌려 보는 실험이다. 코드와 절차는 작게 유지한다.

## 1. 목표

Azure 음성 인식 모델들이 한국어 대화체 음성에서 얼마나 정확하고 빠른지 비교한다.
배치(파일 입력)와 스트리밍(실시간 입력)은 프로토콜이 다르므로 두 트랙으로 나누어 각 트랙의 기준 경로와만 비교한다.
트랙끼리는 순위를 매기지 않는다.

## 2. 데이터와 표본

- 출처: Hugging Face의 KsponSpeech 사본 `Kyudan/KsponSpeech-eval-clean`(리비전 65ac2ed2)과 `Kyudan/KsponSpeech_eval_other`(리비전 6e6ec517)이다. 각각 3,000행 parquet이고 오디오 바이트, `text`, `original_audio_path`가 들어 있다.
- 표본: 분할마다 sha256("kstt-lean-1" + 발화 ID)가 가장 작은 N개를 고른다(`kstt data --per-split N`, 기본 1,000). 같은 시드면 항상 같은 표본이 나오고, 큰 표본은 작은 표본을 포함한다. 읽기 음성 세트는 쓰지 않는다.
- 크기: 기본은 분할마다 1,000개, 합계 2,000 발화(약 2.1시간, run `main`)다. `--per-split 3000`이면 두 분할 전체 6,000 발화(6.45시간, run `full`)다.
- 오디오: 16 kHz 모노 PCM16 WAV로 디코딩해 `data/audio/<split>/<id>.wav`에 둔다. gpt-live는 24 kHz만 받으므로 전송 직전에 24 kHz로 리샘플한다.
- 참조: HF `text` 필드(문장부호가 있는 정제된 구어체 한국어)를 그대로 쓴다. KsponSpeech 원본 전사 기호가 아니다.
- 매니페스트: 기본 표본은 `data/manifest.jsonl`, 다른 크기는 `data/manifest-<N>.jsonl`(예: `data/manifest-3000.jsonl`)이다. 열은 id, split, wav, duration_s, ref이다. 두 분할을 표본 순서대로 번갈아 적으므로 `--limit N`은 양쪽에서 고르게 뽑히고, `manifest-3000.jsonl`의 앞 2,000 발화는 `manifest.jsonl`과 같다.

## 3. 경로 (10개, 2개 트랙: 배치 4, 스트리밍 6)

| 경로 | 트랙 | 모델 | API | 리전 |
|---|---|---|---|---|
| b.azure | 배치 기준 | Azure Speech 기본 모델 | fast transcription 2025-10-15, locales ko-KR | koreacentral |
| b.llm-speech | 배치 | LLM Speech (서비스가 버전 관리) | fast transcription, enhancedMode task=transcribe | eastus |
| b.mai25 | 배치 | MAI-Transcribe-2.5 (preview) | fast transcription, enhancedMode model, locales ko | eastus |
| b.gpt-transcribe | 배치 | gpt-transcribe 2026-07-28 | AOAI `/openai/deployments/<배포>/audio/transcriptions?api-version=2025-04-01-preview`, language=ko | eastus2 |
| s.azure | 스트리밍 기준 | Azure Speech 실시간 기본 모델 | Speech SDK 1.53.1 연속 인식, ko-KR | koreacentral |
| s.llm-speech | 스트리밍 | LLM Speech 스트리밍 (다국어 post-stream refinement, 2026-11부터 Azure Transcribe Streaming 기반) | Speech SDK, PostRefinement + 개방형 언어 감지 | eastus |
| s.azure-transcribe-streaming | 스트리밍 | Azure Transcribe Streaming 11-2026 (public preview) | Speech SDK 연속 인식, model `azure-transcribe-streaming`, ko-KR 힌트 | eastus |
| s.mai-sdk | 스트리밍 | MAI-Transcribe-2-Streaming 2026-08-06 (s.mai-streaming과 같은 모델) | Speech SDK 연속 인식, model `mai-transcribe-2-streaming`, ko-KR | eastus2 |
| s.mai-streaming | 스트리밍 | MAI-Transcribe-2-Streaming 2026-08-06 | WebSocket `/mai/v1/realtime`, language ko | eastus2 |
| s.gpt-live | 스트리밍 | gpt-live-transcribe 2026-07-28 | AOAI realtime transcription 세션 | eastus2 |

- 모든 경로는 Entra ID 토큰(az login)으로 인증한다. 세 계정 모두 키 인증이 꺼져 있다.
- fast transcription 세 경로는 `profanityFilterMode: None`을 보낸다. 기본값 Masked는 욕설을 `***`로 바꿔서 삭제 오류가 된다.
- gpt-transcribe와 gpt-live-transcribe 배포는 구독 전체 할당량이 차서 이 실험용 리소스 그룹에 만들지 못했다. 예전 하네스가 만든 기존 배포(eastus2, 이 리소스 그룹 밖)를 호출만 한다.
- MAI-Transcribe-2-Streaming은 폐기 일정표에 2026-12-04 폐기로 올라 있지만 probe-1(2026-12-07)에서 WebSocket 동작 확인. 실행 중에 안 되면 `routes.yaml`에서 지우고 주석에 이유와 날짜를 남긴다.
- s.azure-transcribe-streaming(2026-12-18 추가): Azure Transcribe Streaming(11-2026 public preview)을 Speech SDK에서 이름으로 고른다(`sdk_model: azure-transcribe-streaming` → `SpeechConfig.model`). `language: ko-KR`은 한국어를 먼저 고려하게 하는 힌트이고 언어를 제한하지 않는다. 엔드포인트는 b.llm-speech와 같은 eastus 리소스다.
- s.mai-sdk(2026-12-18 추가): s.mai-streaming과 같은 MAI-Transcribe-2-Streaming 모델을 WebSocket 대신 Speech SDK로 부른다(`sdk_model: mai-transcribe-2-streaming`, ko-KR). 엔드포인트는 같은 MAI 리소스의 Speech 호스트(`https://<mai-resource>.cognitiveservices.azure.com`, `KSTT_MAI_STREAM_SPEECH_ENDPOINT`)다. 두 경로를 비교하면 같은 모델에서 프로토콜(서비스 끝점 검출 대 0.5초 무음 뒤 client commit)의 영향을 볼 수 있다.
- s.llm-speech 재측정: Microsoft가 2026-11에 LLM Speech 스트리밍을 Azure Transcribe Streaming으로 바꿨으므로 2026-12-18에 같은 설정(PostRefinement + 개방형 언어 감지, eastus)으로 6,000 발화를 다시 측정했다. 2026-12-07 결과는 `runs/full/_old-1207/s.llm-speech.jsonl`에 따로 두었고 보고서에는 새 결과만 쓴다.
- b.llm-speech는 다시 측정하지 않았다. 2026-12-18에 앞 300 발화를 다시 돌려 보니 99%가 2026-12-07과 같은 전사였으므로 기존 결과를 그대로 쓴다.
- 경로 설정은 모두 `configs/routes.yaml`에 있다. 엔드포인트와 배포 이름은 `configs/endpoints.env`(git 제외)에서 읽는다. 변수 이름과 예시는 `configs/endpoints.env.example`에 있다.

## 4. 프로토콜

배치 트랙:
- 발화마다 WAV 하나를 요청 하나로 보내고 요청 시간(request_s)을 기록한다.
- 동시성은 경로당 4(gpt-transcribe는 2)이다.

스트리밍 트랙:
- 발화마다 세션 하나를 연다. 연결과 세션 설정 시간(connect_s)은 따로 기록하고 지연에서 뺀다.
- 클립을 20 ms 조각으로 1배속 전송하고 이어서 무음을 같은 방식으로 보낸다.
- SDK 경로(s.azure, s.llm-speech, s.azure-transcribe-streaming, s.mai-sdk)는 1.5초 무음을 받고 서비스 끝점 검출(service endpointing, 기본 약 500 ms 무음)로 스스로 확정한다. 가설은 확정 구간 텍스트를 이어 붙인 것이다. 네 경로 모두 같은 어댑터(`speech_sdk`)를 쓰고 `routes.yaml`의 `sdk_model`, `language`, `post_refinement`만 다르다.
- 서버 VAD가 없는 경로(s.mai-streaming, s.gpt-live)는 클립 뒤 0.5초 무음(`commit_after_silence_s`)을 보낸 다음 클라이언트가 commit하고 더는 오디오를 보내지 않는다. 무음 제한 500 ms인 클라이언트 VAD를 흉내 낸 것이고 보고서에는 "client commit after 0.5 s silence"로 표시한다. 확정 텍스트는 commit 뒤 첫 `completed` 이벤트의 `transcript`이다.
- 발화마다 first_partial_s(첫 텍스트 이벤트 − 첫 오디오 조각 전송), final_s(마지막 확정 텍스트 도착 − 마지막 클립 조각 전송), 부분 결과 수를 기록하고 p50/p90을 보고한다. commit 경로는 commit_s(commit 전송 − 마지막 클립 조각 전송, 약 0.5초)와 final_after_commit_s(`completed` 도착 − commit 전송)도 기록한다.
- 동시성은 경로당 4 세션이다. s.mai-streaming과 s.gpt-live는 배포 용량(분당 9~10 요청)에 맞춰 2 세션, 분당 8~9 세션 시작으로 제한한다. s.mai-sdk는 같은 모델이지만 Speech 호스트를 거치므로 이 제한 없이 4 세션으로 돌린다(2026-12-18 실행에서 재시도 없음).

공통:
- 408, 429, 5xx, 네트워크 오류, 세션 안의 서비스 오류는 2, 4, 8, 16초 간격으로 최대 5번 시도한다(Retry-After는 쓰지 않는다). 그 밖의 오류는 바로 실패로 기록한다.
- 원응답과 이벤트 목록을 모두 `runs/<run_id>/<route>.jsonl`에 저장하므로 재채점에 새 호출이 필요 없다.
- 다시 실행하면 끝난 발화(ok, empty)는 건너뛰고 실패한 발화만 다시 시도한다. 보고서는 발화마다 마지막 줄을 쓴다.

## 5. 지표

- sCER: NFC, 소문자화, 유니코드 P*/S* 문자 제거, 공백 전부 제거 후 문자 편집 거리를 구한다. 코퍼스 비율 = 편집 수 합 / 참조 문자 수 합이다.
- sCER-L: 공백을 지우기 전에 참조와 가설 양쪽에서 단독 토큰 간투사 `어 음 아 으 흠`을 지운다. 문장부호는 공백으로 바꾸므로 "어,"도 간투사로 본다.
- 실패한 발화는 빈 출력(전부 삭제)으로 세고 실패 수를 따로 보고한다.
- 95% 신뢰구간은 발화 단위 부트스트랩(2,000회)으로 구한다.
- 기준 대비 차이는 같은 발화에 대한 짝지은 부트스트랩으로 구한다(차이, 95% CI, 양측 p). 음수면 기준보다 오류가 적다.
- 트랙별로 eval_clean, eval_other, 전체를 따로 보고한다.

## 6. 실행 방법

저장소 루트에서 실행한다.

```
uv sync
uv run kstt data                                            # HF 다운로드, 표본 추출(분할마다 1,000), WAV와 data/manifest.jsonl 생성
uv run kstt run --limit 4 --run-id probe                     # 경로별 프로브 4발화
uv run kstt run                                             # 2,000 발화 실행 (run-id main, 이어서 실행 가능)
uv run kstt report                                          # reports/main/report.md, per_utterance.csv
```

6,000 발화 전체(run `full`)는 매니페스트만 바꿔 같은 순서로 실행한다.

```
uv run kstt data --per-split 3000                                     # data/manifest-3000.jsonl
uv run kstt run --run-id full --manifest data/manifest-3000.jsonl
uv run kstt report --run-id full --manifest data/manifest-3000.jsonl  # reports/full/report.md, per_utterance.csv
```

`--routes`는 쉼표로 구분한 이름이나 패턴(`b.*`, `s.azure`)을 받는다. 기본값은 전체다. 끝난 발화는 건너뛰므로, run `main` 결과를 다시 쓰려면 commit 경로가 아닌 경로의 `runs/main/<route>.jsonl`을 `runs/full/`에 복사한 뒤 실행한다.

한 경로를 처음부터 다시 측정하려면 기존 `runs/<run_id>/<route>.jsonl`을 하위 폴더로 옮긴 뒤 그 경로만 실행한다. 2026-12-18 추가 실행(s.llm-speech 재측정과 새 경로 2개)의 예:

```
mkdir runs/full/_old-1207 && mv runs/full/s.llm-speech.jsonl runs/full/_old-1207/
uv run kstt run --run-id full --manifest data/manifest-3000.jsonl --routes s.llm-speech,s.azure-transcribe-streaming,s.mai-sdk
```

### Speech SDK 모델 추가

Speech SDK에서 이름으로 고르는 스트리밍 모델(예: `azure-transcribe-streaming`, `mai-transcribe-2-streaming`)은 코드 수정 없이 `routes.yaml`에 경로만 추가하면 된다.

1. `configs/routes.yaml`에 `track: stream`, `adapter: speech_sdk` 경로를 추가하고 `sdk_model`에 모델 이름을 쓴다. 어댑터가 이 값을 `SpeechConfig.model`에 넣는다(Speech SDK 1.52 이상, 이 저장소는 1.53.1).
2. `endpoint`는 그 모델을 서비스하는 리소스의 Speech 호스트(`https://<resource>.cognitiveservices.azure.com`)다. 새 리소스면 변수를 `configs/endpoints.env.example`과 `configs/endpoints.env`에 추가한다.
3. `language`는 `speech_recognition_language`로 보낸다(없으면 ko-KR). `post_refinement: true`면 locale 대신 개방형 언어 감지를 쓴다.
4. `model`, `api`, `region`, `endpointing`은 보고서 머리글에 쓰는 라벨이다. 동시성은 4이고 배포 용량이 작으면 `concurrency`와 `rpm`을 둔다.
5. 4발화로 확인한 다음 같은 run에 그 경로만 추가로 실행한다.

```yaml
  s.new-model:
    track: stream
    adapter: speech_sdk
    model: <모델 이름과 버전>
    api: Speech SDK continuous recognition, model <sdk 모델 이름>, locale ko-KR
    region: ${KSTT_SPEECH_EUS_REGION}
    endpoint: ${KSTT_SPEECH_EUS_ENDPOINT}
    sdk_model: <sdk 모델 이름>
    language: ko-KR
    endpointing: service endpointing
```

```
uv run kstt run --limit 4 --run-id probe --routes s.new-model
uv run kstt run --run-id full --manifest data/manifest-3000.jsonl --routes s.new-model
```

## 7. 일부러 뺀 것

읽기 음성 세트, 잡음이나 코덱 같은 스트레스 조건, 사람 검수, 예산 상한, 사전 등록, 감독자, 원장, 잠금 장치, 동등성 검정, 드리프트 패널, 플러그인 구조는 넣지 않는다.
옛 모델(MAI-Transcribe-2/1.5, gpt-4o-*, whisper, diarize, Voice Live)과 gpt-realtime-whisper도 뺀다. 트랙 간 순위도 매기지 않는다.

## 8. 알려진 한계

- 참조는 정제된 구어체 텍스트(간투사, "같애" 같은 구어형, 아라비아 숫자 포함)이다. 모델 출력 스타일과 다른 부분이 오류로 잡혀 모든 경로의 sCER이 부풀려진다. 절대값보다 같은 트랙 안의 차이를 본다.
- 숫자 표기(아라비아 숫자와 한글 수사)는 정규화하지 않는다. 숫자가 있는 발화에서는 표기 차이가 오류가 된다.
- 지연에는 각 리전까지의 네트워크 거리가 들어간다. 기준 경로는 koreacentral이고 나머지는 eastus나 eastus2이다. connect_s로 거리 차이를 가늠한다.
- 확정 방식이 다르다. SDK 경로는 서비스가 무음을 보고 확정하고, commit 경로는 0.5초 무음 뒤 클라이언트가 확정을 요청한다. 두 방식 모두 final_s에 무음 대기가 들어가지만 서비스 끝점 검출 시간과 0.5초가 정확히 같지는 않다.
- s.mai-sdk와 s.mai-streaming은 같은 모델이지만 확정 방식, 호스트(Speech 호스트 대 WebSocket 호스트), 언어 코드(ko-KR 대 ko), 동시성이 다르다. 둘의 차이는 프로토콜 전체의 차이이고 확정 방식 하나의 효과로 볼 수 없다.
- s.azure-transcribe-streaming은 public preview이고 ko-KR은 힌트일 뿐이므로 짧은 발화를 다른 언어로 받아 적을 수 있다. preview 동안 서비스가 바뀔 수 있으므로 결과 줄의 실행 시각(at)을 함께 본다.
- run `main`의 commit 경로는 클립 끝에서 바로 commit했다. KsponSpeech 클립은 끝이 바짝 잘려 있어(79%가 뒤 무음 0.1초 미만) 마지막 어절을 잃는 일이 많았다(끝 삭제 MAI 0.72 pp, gpt-live 0.67 pp, SDK 경로 0.31 pp). 그래서 commit 전에 0.5초 무음을 넣도록 바꿨다.
- run `fixprobe`(새 방식, main과 같은 앞 160 발화) 결과: MAI는 끝 삭제가 0.93 → 0.38 pp(짝지은 부트스트랩 p<0.001)로 줄어 s.azure 수준이 되었고 sCER은 7.24 → 6.82%(유의하지 않음)였다. gpt-live는 끝 삭제 0.69 → 0.75 pp, sCER 8.57 → 8.30%로 차이가 없었다. 두 경로 모두 실패, 재시도, 무음 구간 환각이 없었다. 보고서는 commit_s가 없는 commit 경로 행을 "client commit at clip end"로 표시하고, 한 run에 두 방식이 섞이면 MIXED로 표시한다. 옛 방식 결과는 `runs/full/_old-clip-commit/`에 따로 두었다.
- gpt-live의 끝 손실은 commit 시점 문제가 아니다. 긴 클립에서 클립이 끝나기 몇 초 전에 텍스트를 멈추는 경우가 있다(E01937, 7.98초 클립에서 끝 약 3초를 두 방식 모두 잃음).
- 새 방식에서 final_s에는 0.5초 무음 대기가 들어간다. run `full`에서 gpt-live는 commit 뒤 `completed`까지 p50 0.59초가 더 걸려 final_s p50이 1.09초이고, MAI는 commit 뒤 p50 0.24초(final_s p50 0.74초)이다. 서비스 끝점 검출 경로(s.azure 0.53초)와는 확정 방식이 달라 직접 비교하지 않는다.
- 배경 음성이 들리는 클립에서 MAI가 무음 구간 동안 배경 음성 텍스트를 결과에 넣을 수 있다(E00244: 짧은 맞장구 발화 앞에 배경 화자의 문장이 붙었다. s.azure와 b.mai25도 같은 배경 음성을 일부 받아 적었다). 드물다(main의 MAI 2,000 세션에서 부분 결과가 확정 결과보다 6자 이상 길었던 경우가 4건).
- MAI와 gpt-live는 분당 8~9 세션이라 6,000 발화에 각각 약 12.5시간, 11시간이 걸린다. MAI-Transcribe-2-Streaming은 폐기 예정일(2026-12-04)이 지났으므로 실행 중에 멈출 수 있다(run `full`에서는 2026-12-09까지 끝까지 동작했고, s.mai-sdk는 2026-12-18에도 동작했다).
- s.llm-speech는 언어를 한국어로 고정할 수 없다(개방형 감지). 짧은 발화가 다른 언어로 감지될 수 있으므로 감지 언어를 이벤트에 저장한다. 문서에 따르면 짧은 발화에서는 표준 결과와 같을 수 있다. 2026-11에 서비스 모델이 Azure Transcribe Streaming으로 바뀌었으므로 2026-12-07 결과(`runs/full/_old-1207/`)와 2026-12-18 결과는 다른 모델의 결과다.
- LLM Speech는 서비스가 버전을 자동으로 바꾸고 MAI-Transcribe-2.5는 preview이다. 결과 줄마다 실행 시각(at)을 남긴다.
- probe-1(2026-12-07) 결과: AOAI v1 전사 경로는 404 DeploymentNotFound라 deployments 경로를 쓴다. MAI-2.5는 `profanityFilterMode`를 받았고, 개방형 언어 감지는 Entra 토큰으로 동작해 5발화 모두 ko-KR로 감지했다. MAI 스트리밍은 WebSocket으로 동작하고 gpt-live는 `languages`를 받았다.
- b.llm-speech는 probe-1과 probe-2(같은 앞 발화들)에서 b.azure와 전사가 같았다. 그래도 응답의 confidence가 0이고(문서상 LLM Speech는 항상 0) 단어 시각과 요청 시간(약 1.5초 대 0.35초)이 달라 enhancedMode는 적용된 것으로 본다. `locales`는 문서상 선택 항목이고 지정하면 품질이 나아질 수 있다.

## 9. 결과

- 2026-12-18 run `full`(6,000 발화, 10개 경로 모두 완료, 실패 0) 요약: [docs/results/2026-12-18-full-10routes.md](../results/2026-12-18-full-10routes.md). s.azure-transcribe-streaming과 s.mai-sdk를 추가하고 s.llm-speech를 다시 측정했다. 나머지 7개 경로는 2026-12-09와 같은 결과 줄이다.
- 2026-12-09 run `full`(8개 경로) 요약: [docs/results/2026-12-09-full.md](../results/2026-12-09-full.md). 이 문서의 s.llm-speech는 모델 전환 전(2026-12-07) 결과다.
- 2026-12-07 run `main`(2,000 발화, commit 경로는 옛 방식) 요약: [docs/results/2026-12-07-main.md](../results/2026-12-07-main.md)
- run `full`의 결론(2026-12-18, 10개 경로):
  - 배치는 MAI-Transcribe-2.5가 가장 정확하다(sCER 6.07%, 기준 9.21%, Δ −3.13 pp). 격차의 약 70%는 참조 표기 스타일 차이다. 스타일을 맞춰 채점해도 −0.95 pp가 남는다.
  - 스트리밍은 MAI-Transcribe-2-Streaming이 두 경로에서 모두 가장 정확하다. 기준은 9.30%다.
    - WebSocket(s.mai-streaming): 7.87%, Δ −1.42 pp
    - Speech SDK(s.mai-sdk): 8.02%, Δ −1.27 pp

    SDK와 WebSocket의 차이(+0.15 pp)는 작지만 유의하다. 이 차이는 SDK가 발화를 여러 구간으로 나눈 19%의 발화에서만 나온다.
  - Azure Transcribe Streaming(preview)은 그대로 채점하면 기준보다 나쁘다(10.23%, Δ +0.94 pp).
    - 간투사·담화어·반복을 빼면 0.54 pp 낫고, 1.5초 이상 발화에서는 스타일 중립 채점으로 0.72 pp 낫다.
    - 1.5초 미만 발화에서는 스타일을 빼도 3.2 pp 나쁘다.
  - LLM Speech 스트리밍은 모델이 바뀐 뒤 11.69%에서 11.15%로 좋아졌다. 그래도 같은 엔진인 Azure Transcribe Streaming보다 0.92 pp 나쁘다. 이 차이는 모두 언어 자동 감지 오류(444 발화)에서 나온다.
  - 첫 부분 결과는 MAI가 가장 빠르다(p50 WebSocket 0.67초, SDK 0.82초). 다만 MAI와 Azure Transcribe Streaming의 첫 부분 결과는 나중에 자주 바뀐다.
  - SDK 경로의 final p50은 s.azure 0.53초, MAI(SDK) 0.84초, Azure Transcribe Streaming 0.94초, LLM Speech 0.94초다. s.azure만 koreacentral이라 약 0.1~0.2초의 리전 이점이 섞여 있다.
  - gpt-transcribe는 기준과 차이가 없다(Δ −0.16 pp, p=0.156). 0.5초 무음 뒤 commit으로 바꾸자 MAI 스트리밍의 끝 단어 손실이 줄었다(같은 발화 sCER −0.49 pp).
  - MAI-Transcribe-2-Streaming의 상태(2026-12-18 확인)는 다음과 같다. 그래서 2027-03-31 뒤로는 다시 측정하지 못할 수 있다.
    - 폐기 일정일 2026-12-04는 지났지만 아직 동작한다.
    - 추론 종료일은 2027-03-31이다.
    - 버전은 2026-08-06 하나뿐이다.
- 전체 표와 발화별 점수(`reports/<run_id>/`)에는 참조 문장이 들어 있어 git에서 뺐다. 6절의 `kstt report`로 다시 만든다.
