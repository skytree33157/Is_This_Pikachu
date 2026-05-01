# Is This Pikachu?

포켓몬 이미지 데이터셋(`PokemonData/`)을 이용해 **ResNet18/ResNet34** 모델로 이미지 분류기를 학습하고, 학습된 모델(`.pth`)을 **Streamlit 웹 앱**에서 불러와 업로드한 이미지의 포켓몬 이름을 예측하는 프로젝트입니다.

---

## 요구 사항

- 언어 : Python 3.x
- 주요 라이브러리 : 
    - PyTorch / torchvision
    - scikit-learn
    - streamlit
    - pillow

---

## Train (train.py)

`train.py`는 `PokemonData/`를 읽어서 학습/테스트를 **8:2로 랜덤 분할**한 뒤, 아래 4가지 실험을 수행합니다.

### 실험 목록

1. `ResNet18_Pretrained_All_Train`
   - ResNet18, ImageNet 사전학습 사용
   - 전체 파라미터 학습(Freeze 없음)

2. `ResNet18_Pretrained_Freeze`
   - ResNet18, ImageNet 사전학습 사용
   - Feature Extractor 고정(Freeze), FC만 학습

3. `ResNet18_Scratch`
   - ResNet18, 사전학습 없음

4. `ResNet34_Pretrained_All_Train`
   - ResNet34, ImageNet 사전학습 사용
   - 전체 파라미터 학습

또한 각 실험마다 `train_repeat = 5`으로 **5번** 학습합니다.

### 실행

```bash
python train.py
```

### 평가 지표

테스트셋에 대해 아래 지표를 출력합니다.

- Precision (macro)
- Recall (macro)

### 모델 저장

각 실험 결과는 다음과 같은 파일로 저장됩니다.

- `ResNet18_Pretrained_All_Train.pth`
- `ResNet18_Pretrained_Freeze.pth`
- `ResNet18_Scratch.pth`
- `ResNet34_Pretrained_All_Train.pth`

`.pth` 내부에는 다음 정보가 들어갑니다.

- `weights`: 모델 state_dict
- `label`: 클래스 이름 목록 (`ImageFolder.classes`)
- `num`: 클래스 개수
- `model_type`: `resnet18` 또는 `resnet34`

### 각 모델 성능 비교
<table>
    <tr>
        <td>실험 이름</td>
        <td>Precision</td>
        <td>Recall</td>
        <td>최종 Loss</td>
    </tr>
    <tr>
        <td>ResNet18_Pretrained_All_Train</td>
        <td>85.35%</td>
        <td>83.11%</td>
        <td>0.1002</td>
    </tr>
    <tr>
        <td>ResNet18_Pretrained_Freeze</td>
        <td>81.69%</td>
        <td>79.12%</td>
        <td>0.5824</td>
    </tr>
    <tr>
        <td>ResNet18_Scratch</td>
        <td>44.60%</td>
        <td>38.44%</td>
        <td>2.3255</td>
    </tr>
    <tr>
        <td>ResNet34_Pretrained_All_Train</td>
        <td>79.53%</td>
        <td>74.23%</td>
        <td>0.2321</td>
    </tr>
</table>
<img src=results/learning_curve_ResNet18_Pretrained_All_Train.png>
<img src=results/learning_curve_ResNet18_Pretrained_Freeze.png>
<img src=results/learning_curve_ResNet18_Scratch.png>
<img src=results/learning_curve_ResNet34_Pretrained_All_Train.png>

- **가장 성능이 좋은 모델**은 **ResNet18_Pretrained_All_Train**
- **가장 성능이 나쁜 모델**은 **ResNet18_Scratch**
- 이를 통해 **pretrain**을 하고, **모델을 알맞게 수정 후 전체를 train**하면 성능이 좋아진다는 것을 알 수 있다
- Restnet 18이 34보다 좀 더 좋은 성능을 보인 이유는  dataset이 작고, training을 적게 했기 때문일 것이다
- **ResNet18_Pretrained_All_Train**이 가장 좋은 성능을 보여줬음에도 불구하고, 그래프를 통해 **overfitting**이 일어났다는 것을 알 수 있다
- 또한 **ResNet18_Scratch**는 **underfitting**이 일어났음을 알 수 있다

---

## Streamlit 실행 (test.py)

`test.py`는 학습된 `.pth` 파일을 로드해서 이미지 1장을 예측하고,

- 예측된 포켓몬 이름 출력
- Top-5 확률 출력
- 예측된 클래스 폴더(`PokemonData/<예측클래스>/`)에서 예시 이미지 1장을 함께 표시합니다

### 사전 준비

`test.py` 상단에서 사용할 모델을 선택합니다.

```python
#select_pth='train_data/ResNet18_Pretrained_All_Train.pth'
#select_pth='train_data/ResNet18_Pretrained_Freeze.pth'
#select_pth='train_data/ResNet18_Scratch.pth'
select_pth='train_data/ResNet34_Pretrained_All_Train.pth'
```

### 실행

```bash
streamlit run test.py
```

웹 페이지에서 이미지를 업로드한 뒤 **실행** 버튼을 누르면 예측 결과가 표시됩니다.

### 실행 결과
<img src='streamlit.png'>

---

## 주의사항

- `pokemon.py`는 실행할 때마다 `random_split`로 train/test가 바뀝니다.  
  실험을 공정하게 비교하려면 시드 고정이 필요합니다.
- Streamlit 앱에서 “예측한 사진”은 예측 클래스 폴더의 **첫 번째 이미지**를 보여줍니다.

---

## 실행 요약

1) 학습 및 모델 생성

```bash
python pokemon.py
```

2) 웹 앱 실행

```bash
streamlit run test.py
```