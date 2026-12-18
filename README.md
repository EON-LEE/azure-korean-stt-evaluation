# azure-korean-stt-evaluation

Azure 음성 인식 모델 10개 경로(배치 4, 스트리밍 6)를 한국어 대화체 음성으로 비교하는 작은 실험이다. 데이터는 KsponSpeech 평가 세트 두 분할의 전체 6,000 발화다.
실험 계획은 [docs/redesign/README.md](docs/redesign/README.md)에, 경로 설정은 [configs/routes.yaml](configs/routes.yaml)에 있다.
최신 결과(run `full`, 2026-12-18, 10개 경로)는 [docs/results/2026-12-18-full-10routes.md](docs/results/2026-12-18-full-10routes.md)에 있다.
- 배치에서는 MAI-Transcribe-2.5가 가장 정확했다(sCER 6.07%, 기준 9.21%).
- 스트리밍에서는 MAI-Transcribe-2-Streaming이 WebSocket(7.87%)과 Speech SDK(8.02%) 모두에서 가장 정확했다(기준 9.30%).
- 2026-12-18에 추가한 Azure Transcribe Streaming(preview)은 10.23%로 기준보다 높았지만, 차이의 대부분은 간투사를 받아쓰지 않는 스타일 때문이다.
- 다시 측정한 LLM Speech 스트리밍은 11.15%였다. 같은 엔진인 Azure Transcribe Streaming과의 차이(0.92 pp)는 언어 자동 감지 오류에서 나온다.

8개 경로 결과(2026-12-09)는 [docs/results/2026-12-09-full.md](docs/results/2026-12-09-full.md)에, 앞선 2,000 발화 실행은 [docs/results/2026-12-07-main.md](docs/results/2026-12-07-main.md)에 있다.

```
uv sync
uv run kstt data --per-split 3000                                     # 데이터 준비: 6,000 발화, data/manifest-3000.jsonl, data/audio/
uv run kstt run --run-id full --manifest data/manifest-3000.jsonl     # 실행: runs/full/<route>.jsonl (중단 후 다시 실행하면 이어서 진행)
uv run kstt report --run-id full --manifest data/manifest-3000.jsonl  # 보고서: reports/full/report.md, per_utterance.csv
```

옵션 없이 `uv run kstt data`, `uv run kstt run`, `uv run kstt report`를 실행하면 분할마다 1,000개씩 2,000 발화 표본(`data/manifest.jsonl`, run `main`)을 쓴다.

엔드포인트는 `configs/endpoints.env`(git 제외)에서 읽고, 인증은 `az login`의 Entra ID 토큰을 쓴다.

## GitHub workflow

- Keep the Copilot app and default GitHub CLI account unchanged.
- Use the existing URL-scoped Git credentials for normal fetch and push operations.
- For repository write operations with GitHub CLI, scope the `EON-LEE` token to the current process only.
- Do not re-include credential configuration, print tokens, weaken branch protection, or force-push.
