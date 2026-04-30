# 한국 번호판 검출 모델 학습 가이드

> AI Hub 공개 데이터셋 + YOLO26n 기반, NVIDIA GPU 환경

---

## 1. 전체 학습 흐름

```
[1단계] 데이터 확보
  AI Hub "자동차 차종/연식/번호판 인식용 영상" 다운로드
       │
[2단계] 데이터 전처리
  AI Hub JSON → YOLO 포맷(txt) 변환
       │
[3단계] 데이터셋 구성
  train / val / test 분할 + data.yaml 작성
       │
[4단계] 모델 학습
  YOLO26n pretrained → 번호판 데이터로 fine-tuning
       │
[5단계] 평가 및 튜닝
  mAP, 오탐/미탐 분석 → 하이퍼파라미터 조정
       │
[6단계] 모델 변환 및 배포
  PyTorch → ONNX → (선택) INT8 양자화 → Edge 배포
```

---

## 2. 환경 준비

### 2.1 시스템 요구사항

```
GPU   : NVIDIA GPU (VRAM 8GB 이상 권장, 4GB도 가능)
CUDA  : 11.8 이상
Python: 3.10 이상
디스크 : 최소 100GB 여유 (데이터셋 + 학습 결과)
```

### 2.2 환경 설치

```bash
# 가상환경 생성
python -m venv plate-training
source plate-training/bin/activate

# PyTorch (CUDA 버전에 맞게 선택)
# https://pytorch.org/get-started/locally/ 에서 확인
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Ultralytics (YOLO26 포함)
pip install ultralytics>=8.3.0

# 데이터 전처리용
pip install tqdm pillow pyyaml

# GPU 확인
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
```

### 2.3 프로젝트 디렉토리 구조

```
plate-training/
├── data/
│   ├── raw/                  # AI Hub 원본 데이터
│   │   ├── images/
│   │   └── labels/           # JSON 라벨
│   ├── yolo/                 # 변환된 YOLO 포맷
│   │   ├── images/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   └── labels/
│   │       ├── train/
│   │       ├── val/
│   │       └── test/
│   └── data.yaml             # 데이터셋 설정 파일
├── scripts/
│   ├── convert_aihub.py      # AI Hub → YOLO 변환
│   ├── split_dataset.py      # train/val/test 분할
│   ├── train.py              # 학습 실행
│   ├── evaluate.py           # 평가
│   └── export.py             # ONNX 변환
├── runs/                     # 학습 결과 (자동 생성)
└── models/                   # 최종 모델
```

---

## 3. 데이터 확보 (AI Hub)

### 3.1 데이터셋 정보

```yaml
데이터셋: "자동차 차종/연식/번호판 인식용 영상"
URL: https://aihub.or.kr/aidata/27727
규모: 번호판 크롭 이미지 약 10만장 + JSON 라벨
포맷: 이미지(JPG) + 라벨(JSON)
```

### 3.2 다운로드 방법

```bash
# 1. AI Hub 웹사이트에서 먼저 다운로드 승인 버튼 클릭 (1회)
# 2. aihubshell로 다운로드

# aihubshell 설치
curl -o aihubshell https://api.aihub.or.kr/api/aihubshell.do
chmod +x aihubshell

# 데이터셋 다운로드 (로그인 필요)
./aihubshell -mode d -datasetkey 27727
```

### 3.3 AI Hub 라벨 JSON 구조 (예상)

AI Hub 번호판 데이터셋의 JSON 라벨은 일반적으로 다음과 같은 구조이다.
실제 다운로드 후 구조가 다를 수 있으므로, 먼저 샘플 JSON 1~2개를 열어서 확인해야 한다.

```json
{
  "image": {
    "file_name": "IMG_001234.jpg",
    "width": 1920,
    "height": 1080
  },
  "annotations": [
    {
      "category": "license_plate",
      "bbox": [520, 340, 180, 50],
      "text": "123가4567"
    }
  ]
}
```

bbox 형식이 `[x, y, width, height]`(COCO 스타일)인지, `[x1, y1, x2, y2]`(좌상단-우하단)인지 반드시 확인해야 한다. YOLO 포맷은 `[x_center, y_center, width, height]`를 0~1 정규화한 값이다.

---

## 4. 데이터 전처리

### 4.1 AI Hub JSON → YOLO 포맷 변환 스크립트

```python
#!/usr/bin/env python3
"""
scripts/convert_aihub.py
AI Hub 번호판 JSON 라벨을 YOLO 포맷으로 변환한다.

[중요] AI Hub 데이터셋마다 JSON 구조가 다를 수 있으므로,
다운로드 후 실제 JSON을 확인하고 아래 파싱 로직을 맞춰야 한다.

YOLO 포맷:
  <class_id> <x_center> <y_center> <width> <height>
  - 모든 값은 이미지 크기 대비 0~1 정규화
  - 번호판 검출만 하므로 class_id = 0 (단일 클래스)
"""

import json
import os
import sys
import shutil
from pathlib import Path
from tqdm import tqdm


def convert_bbox_to_yolo(img_width, img_height, bbox, bbox_format="xywh"):
    """
    bbox를 YOLO 정규화 포맷으로 변환한다.

    Args:
        img_width: 이미지 가로 픽셀
        img_height: 이미지 세로 픽셀
        bbox: 바운딩박스 좌표
        bbox_format:
          "xywh"  → [x, y, width, height] (COCO 스타일, x/y는 좌상단)
          "xyxy"  → [x1, y1, x2, y2] (좌상단-우하단)
          "cxcywh" → [cx, cy, width, height] (이미 중심점 기반)

    Returns:
        (x_center, y_center, width, height) 모두 0~1 정규화
    """
    if bbox_format == "xywh":
        x, y, w, h = bbox
        x_center = (x + w / 2) / img_width
        y_center = (y + h / 2) / img_height
        w_norm = w / img_width
        h_norm = h / img_height

    elif bbox_format == "xyxy":
        x1, y1, x2, y2 = bbox
        x_center = ((x1 + x2) / 2) / img_width
        y_center = ((y1 + y2) / 2) / img_height
        w_norm = (x2 - x1) / img_width
        h_norm = (y2 - y1) / img_height

    elif bbox_format == "cxcywh":
        cx, cy, w, h = bbox
        x_center = cx / img_width
        y_center = cy / img_height
        w_norm = w / img_width
        h_norm = h / img_height

    else:
        raise ValueError(f"지원하지 않는 bbox 포맷: {bbox_format}")

    # 범위 클램핑
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    w_norm = max(0, min(1, w_norm))
    h_norm = max(0, min(1, h_norm))

    return x_center, y_center, w_norm, h_norm


def convert_aihub_to_yolo(
    image_dir: str,
    label_dir: str,
    output_image_dir: str,
    output_label_dir: str,
    bbox_format: str = "xywh",
):
    """AI Hub 데이터를 YOLO 포맷으로 변환한다."""

    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(output_label_dir, exist_ok=True)

    json_files = list(Path(label_dir).rglob("*.json"))
    print(f"JSON 파일 수: {len(json_files)}")

    success = 0
    skip = 0

    for json_path in tqdm(json_files, desc="변환 중"):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # ============================================================
            # [수정 필요] 실제 JSON 구조에 맞게 아래 파싱 로직을 조정하세요.
            #
            # 아래는 예상 구조이며, AI Hub 데이터셋마다 키 이름이 다릅니다.
            # 다운로드 후 샘플 JSON을 열어서 실제 구조를 확인하세요.
            # ============================================================

            # 이미지 정보
            img_info = data.get("image", data)
            file_name = img_info.get("file_name", "")
            img_width = img_info.get("width", 0)
            img_height = img_info.get("height", 0)

            if not file_name or img_width == 0 or img_height == 0:
                skip += 1
                continue

            # 어노테이션
            annotations = data.get("annotations", [])
            if not annotations:
                skip += 1
                continue

            # 이미지 파일 찾기
            img_path = Path(image_dir) / file_name
            if not img_path.exists():
                # 하위 디렉토리 검색
                found = list(Path(image_dir).rglob(file_name))
                if not found:
                    skip += 1
                    continue
                img_path = found[0]

            # YOLO 라벨 생성
            stem = img_path.stem
            label_lines = []

            for ann in annotations:
                category = ann.get("category", "").lower()

                # 번호판 관련 카테고리만 필터링
                if "plate" not in category and "번호판" not in category:
                    continue

                bbox = ann.get("bbox", [])
                if len(bbox) < 4:
                    continue

                xc, yc, w, h = convert_bbox_to_yolo(
                    img_width, img_height, bbox, bbox_format
                )

                # 너무 작거나 비정상적인 bbox 필터링
                if w < 0.01 or h < 0.005:
                    continue

                label_lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

            if not label_lines:
                skip += 1
                continue

            # 이미지 복사
            dst_img = Path(output_image_dir) / f"{stem}.jpg"
            shutil.copy2(img_path, dst_img)

            # 라벨 저장
            dst_label = Path(output_label_dir) / f"{stem}.txt"
            with open(dst_label, "w") as f:
                f.write("\n".join(label_lines) + "\n")

            success += 1

        except Exception as e:
            print(f"오류: {json_path} → {e}")
            skip += 1

    print(f"\n변환 완료: 성공 {success}건, 스킵 {skip}건")


if __name__ == "__main__":
    # ============================================================
    # [수정 필요] 실제 다운로드 경로에 맞게 수정하세요.
    # ============================================================
    convert_aihub_to_yolo(
        image_dir="data/raw/images",
        label_dir="data/raw/labels",
        output_image_dir="data/yolo/images/all",
        output_label_dir="data/yolo/labels/all",
        bbox_format="xywh",  # AI Hub JSON 확인 후 조정
    )
```

### 4.2 변환 후 확인

변환이 끝나면 반드시 시각적으로 확인한다. bbox가 번호판 위치에 정확히 맞는지 몇 장 눈으로 검증해야 한다.

```python
#!/usr/bin/env python3
"""
scripts/verify_labels.py
변환된 YOLO 라벨이 정확한지 시각적으로 확인한다.
"""

import cv2
import os
import random
from pathlib import Path


def visualize_yolo_labels(image_dir, label_dir, num_samples=10):
    images = list(Path(image_dir).glob("*.jpg"))
    samples = random.sample(images, min(num_samples, len(images)))

    for img_path in samples:
        label_path = Path(label_dir) / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue

        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])

                # YOLO → 픽셀 좌표
                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)

                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, "plate", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        out_path = f"data/verify/{img_path.name}"
        os.makedirs("data/verify", exist_ok=True)
        cv2.imwrite(out_path, img)
        print(f"저장: {out_path}")

    print(f"\ndata/verify/ 폴더에서 bbox가 번호판 위치에 맞는지 확인하세요.")


if __name__ == "__main__":
    visualize_yolo_labels(
        image_dir="data/yolo/images/all",
        label_dir="data/yolo/labels/all",
        num_samples=20,
    )
```

---

## 5. 데이터셋 분할

### 5.1 train / val / test 분할

```python
#!/usr/bin/env python3
"""
scripts/split_dataset.py
데이터셋을 train(80%) / val(10%) / test(10%)로 분할한다.
"""

import os
import random
import shutil
from pathlib import Path


def split_dataset(
    image_dir="data/yolo/images/all",
    label_dir="data/yolo/labels/all",
    output_base="data/yolo",
    train_ratio=0.8,
    val_ratio=0.1,
    seed=42,
):
    random.seed(seed)

    images = sorted(Path(image_dir).glob("*.jpg"))
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }

    for split_name, split_images in splits.items():
        img_out = Path(output_base) / "images" / split_name
        lbl_out = Path(output_base) / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in split_images:
            label_path = Path(label_dir) / f"{img_path.stem}.txt"
            if not label_path.exists():
                continue
            shutil.copy2(img_path, img_out / img_path.name)
            shutil.copy2(label_path, lbl_out / label_path.name)

        print(f"{split_name}: {len(split_images)}장")

    print(f"\n총 {n}장 분할 완료")


if __name__ == "__main__":
    split_dataset()
```

### 5.2 data.yaml 작성

```yaml
# data/data.yaml

path: /absolute/path/to/data/yolo   # 데이터셋 루트 (절대경로)
train: images/train
val: images/val
test: images/test

nc: 1                               # 클래스 수 (번호판 1개)
names:
  0: license_plate
```

---

## 6. 모델 학습

### 6.1 학습 스크립트

```python
#!/usr/bin/env python3
"""
scripts/train.py
YOLO26n pretrained 모델 위에 번호판 검출을 fine-tuning한다.
"""

from ultralytics import YOLO


def train():
    # YOLO26n pretrained 모델 로드 (COCO 사전학습 가중치)
    model = YOLO("yolo26n.pt")

    # 학습 실행
    results = model.train(
        data="data/data.yaml",

        # 학습 기본 설정
        epochs=100,             # 에폭 수 (데이터 규모에 따라 조정)
        imgsz=640,              # 입력 이미지 크기
        batch=16,               # 배치 크기 (VRAM에 따라 조정)
                                #   8GB VRAM → batch=16
                                #   4GB VRAM → batch=8

        # 옵티마이저
        optimizer="auto",       # YOLO26은 MuSGD 자동 선택
        lr0=0.01,               # 초기 학습률
        lrf=0.01,               # 최종 학습률 비율

        # 데이터 증강
        hsv_h=0.015,            # 색상 변환
        hsv_s=0.7,              # 채도 변환
        hsv_v=0.4,              # 밝기 변환
        degrees=5.0,            # 회전 (번호판은 크게 기울지 않으므로 작게)
        translate=0.1,          # 이동
        scale=0.5,              # 스케일
        flipud=0.0,             # 상하 반전 (번호판은 사용 안 함)
        fliplr=0.5,             # 좌우 반전
        mosaic=1.0,             # 모자이크 증강
        mixup=0.1,              # 믹스업

        # 저장 및 로깅
        project="runs/plate_detect",
        name="yolo26n_plate_v1",
        save=True,
        save_period=10,         # 10 에폭마다 체크포인트 저장
        plots=True,             # 학습 그래프 저장

        # 기타
        patience=20,            # 20 에폭 동안 개선 없으면 조기 종료
        workers=8,              # 데이터 로딩 워커 수
        device=0,               # GPU 디바이스 번호
        exist_ok=True,
    )

    print(f"\n학습 완료. 결과: runs/plate_detect/yolo26n_plate_v1/")
    print(f"최적 모델: runs/plate_detect/yolo26n_plate_v1/weights/best.pt")


if __name__ == "__main__":
    train()
```

### 6.2 CLI로 학습 실행 (스크립트 없이)

```bash
yolo detect train \
    model=yolo26n.pt \
    data=data/data.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    project=runs/plate_detect \
    name=yolo26n_plate_v1 \
    device=0
```

### 6.3 학습 중 모니터링

```bash
# 학습 로그 실시간 확인
tail -f runs/plate_detect/yolo26n_plate_v1/results.csv

# TensorBoard로 시각화 (선택)
pip install tensorboard
tensorboard --logdir runs/plate_detect/
```

### 6.4 학습 중단 후 재개

```python
from ultralytics import YOLO

# 마지막 체크포인트에서 재개
model = YOLO("runs/plate_detect/yolo26n_plate_v1/weights/last.pt")
model.train(resume=True)
```

---

## 7. 평가

### 7.1 평가 스크립트

```python
#!/usr/bin/env python3
"""
scripts/evaluate.py
학습된 모델의 성능을 평가한다.
"""

from ultralytics import YOLO


def evaluate():
    model = YOLO("runs/plate_detect/yolo26n_plate_v1/weights/best.pt")

    # Validation 세트 평가
    metrics = model.val(
        data="data/data.yaml",
        split="test",       # test 세트로 최종 평가
        imgsz=640,
        batch=16,
        device=0,
        plots=True,         # PR curve, confusion matrix 등 생성
    )

    print(f"\n=== 평가 결과 ===")
    print(f"mAP@0.5     : {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision    : {metrics.box.mp:.4f}")
    print(f"Recall       : {metrics.box.mr:.4f}")


def test_single_image(image_path):
    """단일 이미지에서 번호판 검출 테스트."""
    model = YOLO("runs/plate_detect/yolo26n_plate_v1/weights/best.pt")
    results = model(image_path, conf=0.5)

    for r in results:
        print(f"검출 수: {len(r.boxes)}")
        for box in r.boxes:
            print(f"  bbox: {box.xyxy[0].tolist()}, conf: {box.conf[0]:.3f}")

        # 결과 이미지 저장
        r.save(filename="test_result.jpg")
        print("결과 저장: test_result.jpg")


if __name__ == "__main__":
    evaluate()
```

### 7.2 목표 성능 기준

| 지표 | 목표값 | 의미 |
|------|--------|------|
| mAP@0.5 | ≥ 0.85 | 번호판 검출 정확도 |
| Precision | ≥ 0.90 | 검출한 것 중 실제 번호판 비율 |
| Recall | ≥ 0.85 | 실제 번호판 중 검출 비율 |

목표에 미달하면 8장 "성능이 안 나올 때" 참고.

---

## 8. 성능이 안 나올 때 체크리스트

### 8.1 데이터 문제 (가장 흔함)

```
□ 라벨이 정확한가?
  → verify_labels.py로 시각적 확인
  → bbox가 번호판을 정확히 감싸는지

□ 데이터 양이 충분한가?
  → 최소 3,000장 이상 권장
  → 부족하면 Roboflow에서 해외 번호판 데이터를 추가하거나 증강

□ 다양한 조건이 포함되어 있는가?
  → 주간/야간, 맑음/흐림, 근거리/원거리, 각도 다양
  → 특정 조건만 있으면 해당 조건에서만 잘 됨

□ 클래스 불균형은 없는가?
  → 번호판 크기(bbox 면적) 분포 확인
  → 너무 작은 번호판만 있으면 큰 번호판 데이터 추가
```

### 8.2 학습 설정 문제

```
□ 에폭이 충분한가?
  → loss가 아직 줄어들고 있으면 에폭 늘리기
  → 100 → 200 → 300

□ 배치 크기가 너무 작은가?
  → 가능한 VRAM 내에서 최대한 키우기
  → batch=8 → 16 → 32

□ 학습률이 적절한가?
  → lr0=0.01이 기본, 안 되면 0.001로 낮추기

□ 오버피팅인가?
  → train loss는 낮은데 val loss가 높으면 오버피팅
  → 데이터 증강 강화, dropout 추가, 에폭 줄이기
```

### 8.3 모델 크기 문제

```
□ nano 모델이 너무 작은가?
  → yolo26s.pt로 업그레이드 (학습 시만 s 사용, 이후 다시 nano로 distillation)
  → 또는 s 모델로 학습한 결과가 n 모델보다 얼마나 좋은지 비교
```

---

## 9. 모델 변환 및 배포

### 9.1 ONNX 변환

```python
#!/usr/bin/env python3
"""
scripts/export.py
학습된 모델을 ONNX로 변환한다.
"""

from ultralytics import YOLO


def export_onnx():
    model = YOLO("runs/plate_detect/yolo26n_plate_v1/weights/best.pt")

    # ONNX 변환
    model.export(
        format="onnx",
        imgsz=640,
        simplify=True,       # ONNX 그래프 최적화
        opset=17,
        dynamic=False,       # Edge에서는 고정 크기가 안정적
    )

    print("ONNX 변환 완료: runs/plate_detect/yolo26n_plate_v1/weights/best.onnx")


def export_tflite():
    """TFLite 변환 (Coral TPU 사용 시)"""
    model = YOLO("runs/plate_detect/yolo26n_plate_v1/weights/best.pt")

    model.export(
        format="tflite",
        imgsz=640,
        int8=True,           # INT8 양자화
    )

    print("TFLite 변환 완료")


if __name__ == "__main__":
    export_onnx()
```

### 9.2 변환된 모델 테스트

```python
# ONNX 모델로 추론 테스트
from ultralytics import YOLO

model = YOLO("runs/plate_detect/yolo26n_plate_v1/weights/best.onnx")
results = model("test_image.jpg", conf=0.5)
print(f"ONNX 검출 수: {len(results[0].boxes)}")
```

### 9.3 Edge 배포

```bash
# 학습 서버에서 Edge(Raspberry Pi)로 모델 복사
scp runs/plate_detect/yolo26n_plate_v1/weights/best.onnx \
    pi@<PI_IP>:~/parking-guard-edge/models/plate_detect.onnx
```

---

## 10. 차량 검출 모델은?

차량 검출은 별도 학습 없이 YOLO26n pretrained(COCO) 모델을 그대로 사용하면 된다. COCO 데이터셋에 car, truck, bus 등 차량 클래스가 이미 포함되어 있기 때문이다.

```python
from ultralytics import YOLO

# 차량 검출: pretrained 모델 그대로 사용
model = YOLO("yolo26n.pt")

# ONNX 변환 (차량 검출용)
model.export(format="onnx", imgsz=640, simplify=True)

# → 이 모델을 Edge의 vehicle_detect.onnx로 배포
```

다만 Edge 코드의 detector.py에서 차량 클래스(car=2, truck=7, bus=5)만 필터링하도록 수정이 필요하다.

```python
# detector.py에서 차량 클래스만 필터링
VEHICLE_CLASSES = {2, 5, 7}  # car, bus, truck (COCO 기준)

def _postprocess(self, outputs, original_shape):
    results = []
    for det in outputs[0][0]:
        cls_id = int(det[5])
        if cls_id not in VEHICLE_CLASSES:
            continue
        # ... 나머지 동일
```

---

## 부록: 빠른 시작 요약

전체 과정을 한 번에 실행하는 순서:

```bash
# 1. 환경 설치
pip install ultralytics torch torchvision tqdm pillow pyyaml

# 2. AI Hub 데이터 다운로드 후 data/raw/에 배치

# 3. JSON → YOLO 변환
python scripts/convert_aihub.py

# 4. 라벨 확인 (data/verify/ 폴더에서 눈으로 검증)
python scripts/verify_labels.py

# 5. 데이터셋 분할
python scripts/split_dataset.py

# 6. data.yaml 작성 (경로 수정)

# 7. 학습 실행
python scripts/train.py
# 또는
yolo detect train model=yolo26n.pt data=data/data.yaml epochs=100 imgsz=640 batch=16

# 8. 평가
python scripts/evaluate.py

# 9. ONNX 변환
python scripts/export.py

# 10. Edge로 배포
scp best.onnx pi@<IP>:~/parking-guard-edge/models/plate_detect.onnx
```
