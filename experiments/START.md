# A/B 시작 기록

기준 커밋: 2915a7ea3d5b56c286034a5060d9fc90627c8015.
논문: https://arxiv.org/html/2509.21309v2 (Sections 5, Appendix D).
상태: A 문헌 정리 시작 가능. B 서버 환경 미확인, 영상 생성 미실행.

## A: 평가 지표와 실험의 1차 정리

| 지표 | 정의/입력 | 한계 |
|---|---|---|
| PIS | 1/(1+std(C)/(abs(mean(C))+epsilon)); SAM2 마스크에서 추출한 운동량 시계열. 포물선은 vx, ay | 일정한 값인지 평가하며 목표 속도/중력/궤적 일치를 보장하지 않음. 추적·미분 노이즈에 민감 |
| BC | VBench background consistency; 생성 영상 | 배경 일관성이지 물리 정확도나 종합 화질이 아님 |
| MS | VBench motion smoothness; 생성 영상 | 부드러운 운동도 물리적으로 틀릴 수 있음 |
| Normalized absolute error | Table 2의 NND 예측 상태 대 기준 상태 오차 | 영상 생성 오차와 구분. 정확한 정규화 방식은 재현 전 추가 확인 |

주요 실험: 12개 운동 × 운동별 24 prompts, Sora/Veo3/CogVideoX-5B/Wan2.2/PhyT2V 비교;
초기 상태 조절; MLP 제거·학습 데이터 10/100/500 ablation; 실제 낙하 영상 학습.
기준 시뮬레이션 영상의 점수와, 기준 궤적을 동일 생성기에 입력하는 oracle 비교는 별개다.

코드: evaluation_PIS/sam2_pipeline.py → masked_physical_features_pis.py.
포물선 motion_type=4. 구현은 평활화·양 끝 3프레임 제거 후 유효 구간에서 6프레임을 선택한다.
마스크 누락 시 0이 삽입되므로 추적 품질을 별도로 확인할 것.
PIS 코드의 실제 계산은 abs(mean)을 사용한다.
BC/MS 구현·설치, SAM2 가중치 및 평가 경로는 후속 확인 대상.

## B: 현재 실행 장애물

- 실제 파일명은 inference_linear_withprompts.py (소문자 linear).
- NND/CogVideoX/LoRA 경로가 placeholder다.
- 원본은 설정 3개 × prompt 10개 = 영상 30개를 실행한다.
- 파일 import만으로 NND/NoiseWarp가 실행되므로 점검에서 import하지 않는다.
- seed가 NoiseWarp 뒤에서 설정된다.
- requirements.txt에는 torchdiffeq가 빠져 있다.
- requirements.txt의 전체 index가 PyTorch cu118 주소로 지정되어 있다.
  기존 README 권장 환경은 Python 3.10 / PyTorch 2.5.1 / CUDA 12.6이었다.
  무작정 일괄 설치하기 전에 서버 환경에 맞춰 설치 방식을 결정할 것.
- 제공 git/CommonSource는 rp 내부에서 찾는 실행 의존 코드다. 삭제하지 않는다.
- NND 예측 시간 간격 DT와 출력 영상 FPS를 구분해야 한다.

## 서버 점검

저장소 루트에서 원하는 Python 환경을 활성화한 뒤:

```bash
python scripts/preflight.py --output runs/preflight.json
```

이미 모델이 있다면 실제 경로를 지정한다:

```bash
python scripts/preflight.py --model-dir /actual/path/CogVideoX-5b --lora /actual/path/weights.safetensors --output runs/preflight.json
```

자동 설치·다운로드·영상 생성은 하지 않는다. JSON을 공유하면 다음 수정 범위를 결정할 수 있다.
현재 B 실행 adapter가 없으므로 종료 코드 1은 의도된 결과다.
model_index.json 존재 확인은 전체 가중치·API 호환성 검증이 아니다.
기록된 GPU 전체 메모리는 최대 사용 VRAM이 아니다.

## 다음 변경 (아직 미구현)

설정 1개·prompt 1개만 실행하도록 원본에 작은 옵션 추가.
모델 경로와 출력 경로 전달, NoiseWarp 이전 seed 설정.
전체 실행 및 단계별 시간, CUDA 동기화 후 PyTorch max_memory_allocated/reserved 기록.
실패해도 상태·오류 로그 저장. 모델 로딩 포함 여부를 명시.
첫 생성 전 물리 시간/영상 시간, 하강 초기속도와 상승을 요구하는 prompt의 일치 확인.
