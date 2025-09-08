# 🧩 PyTorch 모델 구축 튜토리얼 요약

이 프로젝트는 **PyTorch 공식 튜토리얼**의 *Building the Model* 섹션을 기반으로,  
신경망 모델을 만드는 방법을 단계별로 설명합니다.  

`torch.nn` 모듈을 활용하여 **모델 정의 → 데이터 흐름 확인 → 가중치 탐색**까지  
딥러닝 모델 구축의 기본기를 익힐 수 있습니다.  

---

## 📁 주요 내용

- **`torch.nn` 모듈**  
  신경망 레이어(예: `nn.Linear`, `nn.ReLU`)를 정의하는 핵심 모듈  

- **모델 정의**  
  - `nn.Module` 클래스를 상속받아 직접 정의하는 방법  
  - `nn.Sequential`을 사용하여 레이어를 순차적으로 쌓는 방법  

- **데이터 흐름**  
  `Flatten → Linear → ReLU → Linear → ReLU → Linear → Softmax`  
  순서를 거치며 입력 이미지가 분류 결과로 변환됨  

- **모델 매개변수 확인**  
  `model.named_parameters()`를 이용해 **weights / biases** 확인 가능  

---

## 주요 코드 스니펫

### 모델 클래스 정의
```python
import torch.nn as nn

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits
