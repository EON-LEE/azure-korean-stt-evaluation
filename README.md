# azure-korean-stt-evaluation

Azure 음성 인식 모델 8개 경로(배치 4, 스트리밍 4)를 한국어 대화체 음성(KsponSpeech 평가 세트 2,000 발화)으로 비교하는 작은 실험이다.
실험 계획은 [docs/redesign/README.md](docs/redesign/README.md)에, 경로 설정은 [configs/routes.yaml](configs/routes.yaml)에 있다.

```
uv sync
uv run kstt data      # 데이터 준비: data/manifest.jsonl, data/audio/
uv run kstt run       # 실행: runs/main/<route>.jsonl (중단 후 다시 실행하면 이어서 진행)
uv run kstt report    # 보고서: reports/main/report.md, per_utterance.csv
```

엔드포인트는 `configs/endpoints.env`(git 제외)에서 읽고, 인증은 `az login`의 Entra ID 토큰을 쓴다.

## GitHub workflow

- Keep the Copilot app and default GitHub CLI account unchanged.
- Use the existing URL-scoped Git credentials for normal fetch and push operations.
- For repository write operations with GitHub CLI, scope the `EON-LEE` token to the current process only.
- Do not re-include credential configuration, print tokens, weaken branch protection, or force-push.
