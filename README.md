# 과제 - 신경망을 이용한 손글씨 숫자 인식 

딥러닝 프레임워크 없이 NumPy로 2층 신경망의 핵심 계산을 직접 구현하는 교육용 과제입니다.

목표는 MNIST 정확도 경쟁이 아닙니다. 다음 흐름을 코드, 수식, 배열 shape으로 설명하고 핵심 forward/backward 계산을 직접 작성하는 것이 목표입니다.

```text
입력 -> Affine -> ReLU -> Affine -> logits -> Softmax + Cross Entropy
     <-   dx   <-  dx  <-   dx   <- gradient

Forward -> Loss -> Backward -> Update
```

세부 과제 안내는 함께 배포된 과제 문서 「과제 - 신경망을 이용한 손글씨 숫자 인식」을 먼저 읽으세요.

## 발표 · 실제 MNIST로 따라가는 다섯 단계

**손글씨 `7`을 처음에 `0`으로 읽은 모델은 어떻게 달라질까요?** 1~3단계에서는 같은 이미지 한 장의 첫 예측과 손실을 구합니다. 4단계에서 학습 후 그 이미지를 다시 넣어 보고, 5단계에서 처음 보는 테스트 이미지도 맞히는지 확인합니다.

**발표 순서**는 1번부터 5번까지입니다. 제목을 클릭하면 그림과 발표 멘트가 펼쳐집니다. 한 단계가 끝나면 열린 제목을 다시 눌러 접고 다음 단계를 여세요.

<details>

<summary><strong>1. 데이터 준비 · 손글씨를 모델 입력으로 바꾸기</strong></summary>

![실제 학습 이미지 7과 이를 펼친 784개 픽셀. 주황색 픽셀의 원본 값 247은 255로 나누면 약 0.969가 된다.](docs/images/mnist-01-input.png)

**발표 멘트**

> 왼쪽은 실제 MNIST 손글씨 `7`입니다. 주황색 칸처럼 이미지의 픽셀 하나하나를 숫자로 읽고, 784개를 한 줄로 펼쳐 모델에 넣습니다. 이 입력이 각 숫자의 점수로 어떻게 바뀌는지 다음 그림에서 보겠습니다.

`load_mnist()`는 `28×28` 이미지를 행 순서대로 펼치고 픽셀값을 `255`로 나눕니다. 그림의 주황색 픽셀은 행 15, 열 15에 있으므로 펼친 배열에서는 `15 × 28 + 15 = 435`번 위치에 들어갑니다. 이처럼 이미지 한 장은 `(1, 784)` 배열이 되고, 정답 `7`은 레이블 배열에 따로 들어갑니다. 그림은 손글씨가 잘 보이도록 흰 바탕에 표시했습니다. [데이터 로딩 코드](src/data.py#L16)

</details>

<details>

<summary><strong>2. 순전파 · 학습 전 모델의 첫 예측</strong></summary>

![같은 이미지가 입력 784개에서 Affine 1, ReLU, Affine 2를 거쳐 숫자별 점수 10개가 되는 과정.](docs/images/mnist-02-forward.png)

**발표 멘트**

> 파란 화살표를 따라가면 픽셀 784개가 숫자별 점수 10개가 됩니다. 학습 전에는 모델이 `0`에 가장 높은 점수를 줬습니다. 다음 그림에서는 방금 나온 **같은 점수**로 이 예측의 손실을 계산해 보겠습니다.

첫 번째 `Affine`이 784개 픽셀을 128개 값으로 바꾸고, ReLU가 0 이하인 값을 막습니다. 두 번째 `Affine`은 그 결과에서 `0~9`의 점수 10개를 만듭니다. 그림에서는 학습 전 모델의 가장 큰 점수가 클래스 `0`에 있어서, 같은 손글씨 `7`을 처음에는 `0`으로 예측합니다. [모델 순전파 코드](src/network.py#L83)

</details>

<details>

<summary><strong>3. 손실 계산 · 방금 예측의 오차를 숫자로 나타내기</strong></summary>

![클래스별 Softmax 확률 막대그래프. 초기 예측 0의 확률은 20.90%, 정답 7의 확률은 9.38%이며 손실은 2.3662다.](docs/images/mnist-03-loss.png)

**발표 멘트**

> 앞 단계에서 얻은 점수 10개를 Softmax로 확률로 바꿨습니다. 초록색 막대를 보면 모델이 정답 `7`에 준 확률은 약 `9.38%`이고, 이 값으로 계산한 손실은 `2.3662`입니다. 이 손실에서 출발해 가중치를 어느 방향으로 움직일지 구합니다.

`SoftmaxWithLoss.forward`는 점수를 확률로 바꿉니다. 이 이미지에서 초기 모델이 정답 `7`에 준 확률은 약 `9.38%`입니다. 교차 엔트로피는 그 확률에 `-ln`을 적용하므로 손실은 `2.3662`입니다. 배치 학습에서는 이 계산을 샘플마다 한 뒤 평균을 냅니다. [손실층 순전파 코드](src/losses.py#L29)

</details>

<details>

<summary><strong>4. 역전파와 SGD · 학습 과정과 같은 7의 변화</strong></summary>

![왼쪽은 역전파와 SGD의 흐름, 그리고 0.4561에서 0.0903으로 줄어든 에포크별 학습 손실이다. 오른쪽은 같은 손글씨 7의 학습 전후 비교이며, 예측은 0에서 7로, 정답 확률은 9.38%에서 99.69%로 바뀌었다.](docs/images/mnist-04-training-comparison.png)

**발표 멘트**

> 왼쪽의 주황 화살표는 손실에서 거꾸로 기울기를 구하는 흐름입니다. 미니배치마다 SGD로 가중치를 갱신한 결과, 왼쪽 아래의 학습 손실이 줄었습니다. 이제 오른쪽을 보면, **처음 보여드린 바로 그 손글씨**를 다시 넣었을 때 예측이 `0`에서 `7`로 바뀐 것을 확인할 수 있습니다.

**같은 학습 이미지 `x_train[15]`의 전후 비교**

| 확인한 값 | 학습 전 | 10에포크 학습 후 |
| --- | ---: | ---: |
| 모델의 예측 | `0` | **`7`** |
| 정답 `7`에 준 확률 | `9.38%` | **`99.69%`** |
| 이 이미지의 손실 | `2.3662` | **`0.0031`** |

이 표는 노트북의 기본 설정을 재현해 같은 학습 이미지 한 장에서 확인한 결과입니다. 그림 왼쪽의 선 그래프는 에포크별 학습 손실을 보여줍니다.

손실층에서 구한 기울기가 `Affine 2 → ReLU → Affine 1` 순서로 전달됩니다. 두 Affine은 자기 가중치와 편향의 기울기를 구하고, ReLU는 순전파에서 저장한 마스크로 해당 위치의 기울기를 막습니다. 예를 들어 학습 이미지 한 장으로 `W2[122, 7]`을 약 `0.0270`에서 `0.1051`로 갱신할 수 있습니다. [가중치 한 개의 갱신 예시](docs/images/mnist-04-training.png) · [모델 역전파 코드](src/network.py#L102) · [SGD 코드](src/optimizers.py#L29) · [학습 루프 코드](src/training.py#L68)

</details>

<details>

<summary><strong>5. 테스트 평가 · 처음 보는 손글씨도 맞히는지 확인하기</strong></summary>

![MNIST 테스트셋 첫 10장을 나란히 배치한 격자. 학습 후 9장을 맞혔고, 정답이 5인 이미지 한 장을 6으로 예측했다. 전체 테스트 정확도는 97.05%다.](docs/images/mnist-05-predictions.png)

**발표 멘트**

> 이제 처음의 한 장에서 벗어나, 학습에 쓰지 않은 테스트 이미지로 평가합니다. 화면의 첫 10장 중 `9장`을 맞혔고, 주황 테두리의 `5` 한 장은 `6`으로 읽었습니다. 전체 테스트 이미지 `10,000장`에서 관찰한 정확도는 `97.05%`입니다.

학습을 마친 모델에서 가장 높은 점수의 클래스가 예측값입니다. 그림의 첫 10장에서는 학습 전 `1장`, 학습 후 `9장`이 정답과 일치했습니다. `5`를 `6`으로 예측한 사례도 볼 수 있습니다. **전체 테스트셋 10,000장**을 평가한 정확도는 `97.05%`입니다. 격자의 예측값과 정확도는 노트북에 저장된 실행에서 가져왔습니다. [평가 코드](src/training.py#L172) · [학습 전후 예측 셀](mnist_lab.ipynb#L619)

### 10에포크까지 과적합 징후가 있었는지 확인하기

![왼쪽 그래프에서 학습 손실은 0.4561에서 0.0903으로, 테스트 손실은 0.2664에서 0.0968로 줄었다. 오른쪽 그래프에서 테스트 정확도는 92.53%에서 97.05%로 올랐다.](docs/images/mnist-05-overfitting.png)

**발표 멘트**

> 위 격자는 학습이 끝난 뒤의 결과입니다. 이번에는 학습하는 동안 처음 보는 이미지에서도 성능이 좋아졌는지 보겠습니다. 연습한 이미지에만 잘 맞기 시작하면 학습 손실이 내려가도 테스트 손실은 오를 수 있습니다. 그런데 왼쪽 그래프에서는 두 손실이 함께 내려갔고, 오른쪽의 테스트 정확도는 `92.53%`에서 `97.05%`까지 올랐습니다. 그래서 이 실험에서는 **10에포크까지 뚜렷한 과적합 징후가 없었습니다.**

노트북의 baseline 설정을 재현하면서 매 에포크가 끝난 직후 테스트 이미지 10,000장으로 손실과 정확도를 기록했습니다. 그래프의 첫 점은 1에포크 학습을 마친 시점입니다. [MNIST baseline 설정](mnist_lab.ipynb#L588)

</details>

### 그래프를 노트북에 추가할 위치

그래프는 해당 계산 결과를 얻은 다음 노트북 셀에서 그리면 데이터와 결과가 연결됩니다.

| 그림·그래프 | 넣을 위치 | 사용할 값 |
| --- | --- | --- |
| 손글씨 또는 픽셀 펼치기 | 환경설정의 `load_mnist()` 셀 뒤 | `x_train[i].reshape(28, 28)`을 `imshow()`로 표시하고 `y_train[i]`를 제목에 사용합니다. [데이터 로딩 셀](mnist_lab.ipynb#L91) |
| ReLU 적용 전후 | Day 1의 레이어별 shape 확인 셀 뒤 | 같은 입력으로 첫 Affine의 출력과 ReLU의 출력을 구하고, 같은 은닉 위치의 값을 나란히 비교합니다. [순전파 흐름 셀](mnist_lab.ipynb#L230) |
| 클래스 확률 막대그래프 | Day 1의 초기 손실 계산 셀 뒤 | `criterion.forward()` 직후 `criterion.y_prob[0]`을 `bar()`로 그리고, 첫 샘플의 정답 `y_train[0]`에 해당하는 막대에 표시합니다. [초기 손실 셀](mnist_lab.ipynb#L266) |
| 에포크별 학습 손실 | Day 3의 `history = train(...)` 뒤 | 반환된 `history`를 사용합니다. baseline 셀에 `plot_loss_history(history, label='baseline')` 호출이 이미 있습니다. [기존 그래프 호출](mnist_lab.ipynb#L597) · [그래프 함수](src/training.py#L180) |
| 실제·예측 손글씨 격자 | Day 3의 학습 전후 예측 셀 바로 뒤 | `x_test[:10]`을 `imshow()`로 표시하고 `y_test[:10]`과 `model.predict(x_test[:10]).argmax(axis=1)`을 제목에 사용합니다. [학습 전후 예측 셀](mnist_lab.ipynb#L619) |

## 보충 · 작은 다층 퍼셉트론의 한 번의 학습

<details>

<summary>질의응답용 손계산 예시 펼치기</summary>

MNIST 모델은 이미지 한 장을 펼친 **784개 픽셀**을 받아 은닉층 **128개 값**을 거쳐 숫자 `0~9`의 점수 **10개**를 만듭니다. 은닉층은 하나이고, 가중치를 가진 Affine 층을 두 번 거칩니다. 아래 그림은 같은 계산을 손으로 따라갈 수 있도록 **입력 2개, 은닉 노드 2개, 클래스 2개**로 줄인 예시입니다. 샘플 한 개의 입력은 `[2, 1]`이고 정답은 두 번째 클래스인 `1`입니다.

![작은 다층 퍼셉트론의 학습 흐름. 순전파로 점수 [3, 3]을 구하고, 손실 0.6931에서 역전파를 시작해 마지막에 SGD로 가중치를 갱신한다.](docs/images/perceptron-training-flow.png)

### 1. Forward · 입력에서 점수 만들기

`Affine`은 `x @ W + b`로 점수를 계산합니다. 가중치 `W`의 열 하나가 출력 하나를 담당하고, 편향 `b`는 배치의 모든 샘플에 더해집니다. 각 Affine 층은 역전파에서 쓸 입력을 저장합니다. [Affine 코드](src/layers.py#L40)

```text
입력 x = [[2, 1]]

W1 = [[ 1, -1],     b1 = [0, 0]
      [ 1,  0]]
Affine 1 → [2×1 + 1×1, 2×(-1) + 1×0] = [3, -2]
ReLU     → [3, 0]

W2 = [[1, 0],       b2 = [0, 3]
      [2, 0]]
Affine 2 → [3×1 + 0×2 + 0, 3×0 + 0×0 + 3] = [3, 3]
```

ReLU는 양수 `3`을 그대로 보내고, `-2`를 `0`으로 바꿉니다. 이때 저장하는 마스크는 `[False, True]`입니다. `True`는 역전파에서도 기울기를 막을 자리입니다. 마지막 Affine이 내놓은 `[3, 3]`이 **logits**, 즉 클래스별 점수입니다. [ReLU 코드](src/activations.py#L26)

### 2. Loss · 점수를 확률로 바꾸고 정답과 비교하기

`SoftmaxWithLoss.forward`는 행의 최댓값을 빼고, 지수 함수 `exp`를 적용한 뒤, 그 행의 지수값 합으로 나눕니다. 최댓값을 빼면 지수 계산이 안정적입니다. 각 지수값이 같은 비율로 줄어들기 때문에 행의 합으로 나눈 뒤의 확률은 그대로입니다. [손실층 순전파 코드](src/losses.py#L29)

```text
logits [3, 3] → 최댓값 빼기 [0, 0] → exp [1, 1] → 확률 [0.5, 0.5]
정답 클래스 1의 확률 = 0.5
교차 엔트로피 손실 = -ln(0.5) ≈ 0.6931
```

코드는 역전파에 쓸 확률과 정답을 저장합니다. 손실을 구할 때는 정답 확률에 `1e-7`의 하한을 두어 `log(0)`을 피하고, 배치 안의 샘플별 손실을 평균냅니다. MNIST에서도 10개 점수가 모두 같으면 정답 확률은 `1/10`이고 손실은 `ln(10) ≈ 2.3026`입니다.

### 3. Backward · 손실에서 출발해 각 층의 기울기 구하기

`SoftmaxWithLoss.backward`는 `(확률 - 정답 one-hot) / B`로 logits의 기울기를 구합니다. `B`는 배치 크기입니다. 이 예시의 정답 클래스 `1`은 one-hot으로 `[0, 1]`이고 `B = 1`이므로, 시작 기울기는 **`[0.5, -0.5]`**입니다. 코드에서는 확률 복사본에서 정답 칸의 값만 `1`만큼 뺍니다. [손실층 역전파 코드](src/losses.py#L67)

| 거꾸로 지나는 위치 | 계산 결과 | 값이 이렇게 나오는 이유 |
| --- | --- | --- |
| 두 번째 Affine | `dW2 = [[1.5, -1.5], [0, 0]]`, `db2 = [0.5, -0.5]` | 첫 가중치의 기울기는 저장해 둔 은닉 입력 `3`에 해당 출력 기울기 `0.5`를 곱한 `1.5`입니다. |
| ReLU | `[0.5, 1] → [0.5, 0]` | 두 번째 Affine에서 받은 기울기 중 순전파 입력이 `-2`였던 자리만 막습니다. |
| 첫 번째 Affine | `dW1 = [[1, 0], [0.5, 0]]`, `db1 = [0.5, 0]`, `dx = [0.5, 0.5]` | 마스크를 통과한 기울기와 저장한 원래 입력 `[2, 1]`을 사용합니다. |

두 Affine 층에 적용하는 식은 같습니다. `x`는 **그 층이 순전파에서 받은 입력**, `dout`은 뒤쪽에서 그 층으로 들어온 기울기입니다. `dW`와 `db`는 모델에 모이고, `dx`는 앞 층으로 전달됩니다. [Affine 역전파 코드](src/layers.py#L58) · [모델 역전파 코드](src/network.py#L102)

```text
dW = x.T @ dout          → W와 같은 shape
db = sum(dout, axis=0)   → b와 같은 shape
dx = dout @ W.T          → x와 같은 shape
```

### 4. Update · SGD로 가중치와 편향 갱신하기

SGD는 파라미터마다 `학습률 × 기울기`를 뺍니다. 예를 들어 두 번째 Affine의 첫 가중치는 `1`, 그 기울기는 `1.5`이므로 학습률 `0.1`에서 **`1 - 0.1 × 1.5 = 0.85`**가 됩니다. 모델과 Affine 층이 같은 배열을 공유하기 때문에 배열 안의 값을 **제자리에서** 바꿉니다. [SGD 코드](src/optimizers.py#L29)

`train()`은 미니배치마다 **점수 계산 → 손실 계산 → 기울기 계산 → 파라미터 갱신**을 반복합니다. 같은 예시의 모든 파라미터를 한 번 갱신한 뒤 같은 입력으로 다시 계산하면 손실은 `0.6931`에서 `0.2610`으로 줄어듭니다. [학습 루프 코드](src/training.py#L68)

### 실제 MNIST의 shape와 실행 결과

```text
(B, 784) → Affine 1 → (B, 128) → ReLU → (B, 128)
         → Affine 2 → (B, 10)  → SoftmaxWithLoss → 손실 하나

역전파의 shape  (B, 10) → (B, 128) → (B, 128) → (B, 784)
```

| 검증 | 확인한 결과 |
| --- | --- |
| 전체 pytest | **36개 통과** |
| Gradient Check | 역전파로 계산한 기울기와 수치 미분으로 구한 기울기를 비교해 통과. 허용 상대 오차 `1e-6` |
| 인공 데이터 Smoke | 손실 `1.650 → 0.007`, 모든 파라미터가 바뀐 것을 확인 |
| MNIST baseline | SGD, 학습률 `0.1`, 배치 크기 `128`, 에포크 `10`, 은닉층 크기 `128` |
| MNIST 관찰 결과 | 첫·마지막 에포크 손실 **`0.4561 → 0.0903`**, 테스트 정확도 **`97.05%`**, 학습 시간 **`11.2초`**, 파라미터 **`101,770개`** |

인공 데이터와 MNIST의 수치는 [노트북에 저장된 실행 결과](mnist_lab.ipynb)에서 확인할 수 있습니다. 검증 과정과 학습 관찰은 [보고서](REPORT.md)에, 구현하면서 확인한 내용은 [학습 로그](LEARNING_LOG.md)에 기록합니다.

</details>

## 빠른 시작

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
pip install -r requirements.txt
python download_mnist.py

pytest tests/ -v
python tools/selfcheck.py --day 1
```

처음 전체 테스트가 실패하는 것은 정상입니다. 현재 Day의 TODO를 직접 구현하고 해당 테스트부터 통과시키세요.

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

### Mac

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치합니다. Apple Silicon은 `arm64`, Intel Mac은 `x86_64` 설치 파일을 선택합니다.
2. 터미널을 새로 열고 위 "빠른 시작" 명령을 순서대로 실행합니다.

### Windows

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html) Windows 설치 파일을 설치합니다.
2. 시작 메뉴에서 **Anaconda Prompt (miniconda3)** 를 열고 프로젝트 폴더로 이동합니다.
   ```bat
   cd C:\path\to\mnist-lab
   ```
3. 위 "빠른 시작" 명령을 순서대로 실행합니다. PowerShell에서 `conda activate`가 동작하지 않으면 `conda init powershell` 실행 후 터미널을 다시 엽니다.

### Colab

`mnist_lab.ipynb`를 Colab에서 열고 맨 위 환경설정 셀을 실행하면 저장소 URL과 GitHub token을 묻습니다. 저장소 URL은 `https://github.com/USERNAME/mnist-lab`처럼 입력하고, 공개 저장소라면 token 입력란에서 Enter를 누릅니다.

### 데이터

`python download_mnist.py`가 MNIST를 `data/mnist.npz`에 저장합니다. 노트북이나 `load_mnist()`를 처음 실행할 때도 파일이 없으면 자동으로 내려받습니다. `data/mnist.npz`는 `.gitignore`에 포함되어 있으므로 commit하지 않습니다.

## 직접 구현하는 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 1 | `src/layers.py` | `Affine.forward` |
| 1 | `src/activations.py` | `ReLU.forward` |
| 1 | `src/losses.py` | `SoftmaxWithLoss.forward` |
| 2 | `src/losses.py` | `SoftmaxWithLoss.backward` |
| 2 | `src/activations.py` | `ReLU.backward` |
| 2 | `src/layers.py` | `Affine.backward` |
| 3 | `src/optimizers.py` | `SGD.update` |
| 3 | `src/training.py` | `train()`의 Forward, Loss, Backward, Update 연결 |

`TwoLayerNet`, 데이터 처리, 미니배치, Adam, BatchNorm, Dropout, gradient check, 평가와 그래프 코드는 제공됩니다. 제공 코드를 다시 작성할 필요는 없지만 핵심 함수가 어디서 호출되는지는 읽어야 합니다.

## 3일 진행

| Day | 주제 | 주요 검증 |
| ---: | --- | --- |
| 1 | Forward, logits, loss | 작은 배열 값, shape, 초기 loss |
| 2 | Backward와 chain rule | backward 실제 값, gradient check |
| 3 | SGD와 end-to-end 학습 | Synthetic Smoke, 전체 테스트, MNIST baseline 1회 |

- 정확도 임계값과 learning-rate·optimizer·hidden-size 비교는 필수가 아닙니다.
- 테스트를 빨리 통과했다면 추가 실험보다 수식, shape, 중간값, gradient 흐름을 먼저 설명하세요.
- 실제 MNIST에서는 고정 baseline을 한 번 실행해 loss 감소와 관찰 정확도만 기록합니다.

## AI 활용

AI는 수식과 shape 설명, NumPy API 확인, 자신이 작성한 코드의 오류 메시지 해석에 사용할 수 있습니다. TODO 함수 전체 구현이나 테스트 정답 코드를 생성해 붙여 넣는 용도로 사용하지 않습니다. 받은 설명은 작은 배열, 단위 테스트, gradient check 중 하나로 직접 검증하고 `LEARNING_LOG.md`와 `REPORT.md`에 기록합니다.

## 완료 기준

```bash
python tools/selfcheck.py --all
```

다음을 모두 완료하면 과제를 마친 것입니다.

- 전체 테스트와 gradient check 통과
- Synthetic Smoke에서 loss 감소와 parameter 변화 확인
- MNIST baseline 1회 실행과 loss 변화 기록
- `REPORT.md`와 AI·참고 기록 작성
- 핵심 계산을 코드 없이 수식과 shape으로 설명

높은 정확도나 여러 설정 실험은 완료 기준이 아닙니다.
