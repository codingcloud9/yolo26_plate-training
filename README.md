# License Plate OCR Training

이 저장소는 **크롭된 번호판 이미지**에서 번호판 내부 문자열만 읽는 **OCR 학습/평가용 프로젝트**입니다.

## 현재 범위

- 입력: 번호판만 잘린 이미지
- 출력:
  - `text`: 원문 문자열
  - `normalized_text`: 정규화된 문자열
- 포함 기능:
  - raw JSON → OCR manifest 변환
  - 데이터 검증
  - train/val/test 분할
  - TrOCR fine-tuning (주 파이프라인)
  - CRNN + CTC 학습 (경량 레거시)
  - 평가
  - 단일 이미지 추론
- 제외 기능:
  - 번호판 검출(detection)
  - ONNX export

`plate_detection_training_guide.md`는 검출 기준 문서이고, 현재 구현은 **OCR 전용 파이프라인**입니다.

## 데이터 형식

### 입력 폴더

- 이미지: `data/raw/images/`
- 라벨: `data/raw/labels/`

### 라벨 JSON 예시

```json
{
  "imagePath": "01가0785.jpg",
  "value": "01가0785",
  "id": "615d8372-90f6-48eb-a14b-26cd7b3448f8"
}
```

설명:
- `imagePath`: 이미지 파일명
- `value`: OCR 정답 문자열
- `id`: 샘플 식별자

정답 문자열의 source of truth는 **파일명 아닌 JSON의 `value`** 입니다.

## 정규화 규칙

`normalized_text`는 아래 규칙으로 생성됩니다.

- Unicode NFC 정규화
- 앞뒤 공백 제거
- 내부 공백 제거
- 하이픈 제거
- 영문은 대문자화
- 한글/숫자는 그대로 유지

예:
- `12 가-3456` → `12가3456`

## 설치

```bash
pip install -r requirements.txt
```

`requirements.txt`에는 torch만 표기되어 있습니다.
환경에 따라 CPU/CUDA 설치 방식이 다를 수 있으니 필요하면 PyTorch 공식 가이드 기준으로 맞춰 설치하세요.

예시:
- CPU만 사용할 때: `--device cpu`
- NVIDIA GPU 사용할 때: `--device cuda`

## 전체 사용 순서

### 1. raw 데이터 → OCR manifest 생성

```bash
python scripts/convert_aihub.py
```

생성 결과:
- `data/ocr/samples.jsonl`
- `data/ocr/charset.txt`

### 2. 데이터 검증

```bash
python scripts/verify_labels.py
```

확인 내용:
- 이미지 열기 가능 여부
- 빈 문자열 여부
- `normalized_text` 존재 여부
- 중복 여부
- 문자 집합 요약
- 샘플 엔트리 출력

### 3. train / val / test 분할

```bash
python scripts/split_dataset.py
```

생성 결과:
- `data/ocr/train.jsonl`
- `data/ocr/val.jsonl`
- `data/ocr/test.jsonl`

### 4. 학습

#### TrOCR (권장)

`microsoft/trocr-large-printed` 기반 Transformer OCR.
사전학습된 ViT 백본을 활용하므로 CRNN 대비 높은 정확도를 기대할 수 있습니다.
첫 실행 시 모델이 자동 다운로드됩니다 (약 1.3GB).

```bash
python scripts/train_trocr.py --epochs 10 --batch 8 --device cuda
```

저장 위치:
- `runs/ocr/trocr/best/` ← val_exact 기준 최고 성능
- `runs/ocr/trocr/last/` ← 마지막 epoch

> **주의:** 재학습 시 같은 `--name`을 사용하면 기존 가중치가 덮어씌워집니다.
> 기존 가중치를 보존하려면 `--name`을 변경하세요.
>
> ```bash
> python scripts/train_trocr.py --name trocr_v2 --epochs 10 --device cuda
> ```

#### CRNN (경량 레거시)

랜덤 초기화 기반 경량 모델. 빠른 실험용.

```bash
python scripts/train.py --epochs 20 --batch 8 --device cuda
```

저장 위치: `runs/ocr/crnn_ctc/`

### 5. 평가

#### TrOCR

```bash
python scripts/evaluate_trocr.py --manifest data/ocr/test.jsonl --device cuda
```

#### CRNN

```bash
python scripts/evaluate.py --manifest data/ocr/test.jsonl --device cpu
```

출력 지표:
- `raw_exact_match`
- `normalized_exact_match`
- `cer`

### 6. 단일 이미지 추론

#### TrOCR

```bash
python scripts/evaluate_trocr.py --image data/raw/images/01가0785.jpg --device cuda
```

#### CRNN

```bash
python scripts/evaluate.py --image data/raw/images/01가0785.jpg --device cpu
```

출력 예:

```text
image: ...
text: 01가0785
normalized_text: 01가0785
```

### 7. export

```bash
python scripts/export.py
```

현재는 Python-only 버전이라 ONNX export는 구현되어 있지 않습니다.

## 주요 스크립트

- `scripts/convert_aihub.py`
  - raw JSON/이미지를 읽어 OCR manifest 생성
- `scripts/verify_labels.py`
  - OCR 데이터 무결성 검증
- `scripts/split_dataset.py`
  - train/val/test 분할
- `scripts/train_trocr.py`
  - TrOCR fine-tuning (microsoft/trocr-large-printed 기반, 높은 정확도)
- `scripts/evaluate_trocr.py`
  - TrOCR 모델 평가 및 단일 이미지 추론
- `scripts/train.py`
  - CRNN + CTC 학습 (경량 레거시, 랜덤 초기화)
- `scripts/evaluate.py`
  - CRNN 모델 평가 및 단일 이미지 추론
- `scripts/export.py`
  - 현재는 export 미구현 안내용
- `scripts/ocr_common.py`
  - 정규화, charset, JSONL 처리 공용 함수

## 산출물 구조

```text
data/
├─ raw/
│  ├─ images/
│  └─ labels/
└─ ocr/
   ├─ samples.jsonl
   ├─ charset.txt
   ├─ train.jsonl
   ├─ val.jsonl
   └─ test.jsonl

runs/
└─ ocr/
   ├─ trocr/              ← 주 파이프라인
   │  ├─ best/            (HuggingFace 형식)
   │  └─ last/
   └─ crnn_ctc/           ← 경량 레거시
      └─ metadata.json
```

## 참고 사항

- 터미널에서 한글이 깨져 보일 수 있어도, 파일 자체 UTF-8 데이터는 정상일 수 있습니다.
- `data/data.yaml`은 이전 detection 흐름의 산물이라 현재 OCR 파이프라인에서는 사용하지 않습니다.
