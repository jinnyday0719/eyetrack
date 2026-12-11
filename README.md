# EyeTrack

흑백 눈 이미지에서 동공 중심과 위·아래 눈꺼풀의 좌표를 찾는 모델이다. PyTorch 모델 정의, 라벨링한 학습 프레임, 학습된 가중치, 좌우 눈 영상 추론 예제를 제공한다.

## 모델

`EyeTrackerHighRes`는 Conv–Mish–MaxPool 블록 4개를 공유하고, 동공·위 눈꺼풀·아래 눈꺼풀 각각에 좌표 회귀 헤드를 둔다. 학습 파라미터는 **26,717,958개**다.

| 항목 | 형식 |
| --- | --- |
| 입력 `image` | `float32`, `[N, 1, 128, 128]`. 눈 영역을 정사각형으로 잘라 흑백 변환하고 128×128로 리사이즈한 뒤 픽셀 값을 `0–1`로 정규화한다. |
| 출력 `keypoints` | `float32`, `[N, 6]`. 동공 중심 `(x, y)`, 위 눈꺼풀 `(x, y)`, 아래 눈꺼풀 `(x, y)` 순서다. 좌표는 128×128 입력 이미지의 픽셀 기준이다. |
| ONNX | Opset 17. PyTorch 체크포인트와 ONNX의 가중치 텐서 20개가 일치한다. |

`model.py`에 PyTorch 모델 정의가 있다. 원본 학습 스크립트와 당시 하이퍼파라미터는 확보하지 못했다. 모델 정밀도와 처리량은 별도로 측정해야 한다.

## 학습 데이터

[`eyetrack-labelme.zip`](eyetrack-labelme.zip)을 풀면 `train_frames/`에 128×128 PNG **600장**과 LabelMe JSON **599개**가 들어 있다. 이 프로젝트를 위해 직접 만든 데이터이며 원래 파일과 라벨을 보존했다.

| 라벨 | 좌표 |
| --- | --- |
| `pupil` | 동공 중심 |
| `lid_t` | 위 눈꺼풀 |
| `lid_b` | 아래 눈꺼풀 |

- `00506.png`에는 JSON 라벨이 없다.
- `00081.json`, `00085.json`, `00212.json`, `00314.json`에는 중복 라벨이 있다.
- 라벨 3개가 하나씩 들어 있는 프레임은 438장이다. 위·아래 눈꺼풀만 하나씩 표시된 프레임은 157장이다. 좌표 회귀에 쓸 때는 누락된 좌표의 손실을 마스킹하고 중복 라벨을 검토한다.
- JSON의 `imageData`에는 대응하는 PNG와 동일한 픽셀이 내장돼 있다. 데이터 로더는 `imagePath`의 PNG 또는 `imageData`를 읽을 수 있다.

## 가중치와 데모

[PyTorch 가중치](model/cuset.pth.zip)와 [데모용 ONNX 모델](model/custom_model.onnx.zip)은 `model/` 폴더에 ZIP으로 들어 있다.

1. 저장소 루트에서 `python -m zipfile -e model/custom_model.onnx.zip model/`을 실행해 ONNX 모델을 푼다.
2. 같은 시점에 촬영한 왼눈·오른눈 영상을 `videos/left.mp4`와 `videos/right.mp4`에 둔다. 데모 입력 영상은 직접 준비한다.
3. 저장소 루트에서 실행한다.

   ```sh
   python -m pip install -r requirements.txt
   python main.py
   ```

`main.py`는 좌우 눈의 랜드마크를 그린 뒤 보정, 깜빡임 처리, One Euro Filter를 적용해 시선 방향을 하나의 점으로 표시한다. `Space`는 일시정지, `Q`는 종료다. `Z/X/C/V/B`로 중앙·위·아래·왼쪽·오른쪽을 보정한다. `A/S/D`로 눈을 보통으로 뜬 상태·감은 상태·크게 뜬 상태를 기록한다.

PyTorch에서 가중치를 불러오려면 저장소 루트에서 `python -m zipfile -e model/cuset.pth.zip model/`로 압축을 풀고 `torch`를 설치한 뒤 아래처럼 사용한다.

```python
import torch

from model import EyeTrackerHighRes

model = EyeTrackerHighRes()
weights = torch.load("model/cuset.pth", map_location="cpu", weights_only=True)
model.load_state_dict(weights)
model.eval()
```
