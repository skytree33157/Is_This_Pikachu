import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import precision_score, recall_score
import matplotlib.pyplot as plt
import os

train_repeat = 5


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 전처리
preprocess = models.ResNet18_Weights.DEFAULT.transforms()

# dataset 로드
full_dataset = datasets.ImageFolder(root='PokemonData', transform=preprocess)

# train/test 분리
train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
num_classes = len(full_dataset.classes)

# 4가지 실험 : 모델 차이, 사전학습 여부, Feature Extractor 고정 여부
four_test = [
    {"name": "ResNet18_Pretrained_All_Train", "model": models.resnet18, "weights": models.ResNet18_Weights.DEFAULT, "freeze": False},
    {"name": "ResNet18_Pretrained_Freeze", "model": models.resnet18, "weights": models.ResNet18_Weights.DEFAULT, "freeze": True},
    {"name": "ResNet18_Scratch", "model": models.resnet18, "weights": None, "freeze": False},
    {"name": "ResNet34_Pretrained_All_Train", "model": models.resnet34, "weights": models.ResNet34_Weights.DEFAULT, "freeze": False}
]

os.makedirs("results", exist_ok=True)

def evaluate_loss_and_predictions(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    true_labels, predicted_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * inputs.size(0)

            _, predicted = torch.max(outputs, 1)
            true_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(predicted.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, true_labels, predicted_labels

# 각 실험 실행
for test in four_test:
    print(f"\n{test['name']}\n")
    
    # 모델 초기화
    model = test["model"](weights=test["weights"])
    
    # Freeze 설정
    if test["freeze"]:
        for param in model.parameters():
            param.requires_grad = False
            
    # FC Layer 수정
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss() # loss func : 정답과 모델의 예측값 비교하여 loss 계산
    optimizer = optim.Adam(model.parameters(), lr=0.001) # optimizer : 모델의 가중치를 업데이트


    train_loss_list=[]
    test_loss_list=[]

    for repeat in range(train_repeat):

        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad() # optimizer 초기화
            outputs = model(inputs) # forward : 모델에 입력값을 넣어 예측값 계산
            loss = criterion(outputs, labels) # loss 계산
            loss.backward() # backward : loss를 모델의 가중치에 대해 기울기 계산
            optimizer.step() # optimizer 업데이트

            running_loss += loss.item() * inputs.size(0)
            
        train_loss = running_loss / len(train_loader.dataset)
        test_loss, true_labels, predicted_labels = evaluate_loss_and_predictions(model, test_loader, criterion)

        train_loss_list.append(train_loss)
        test_loss_list.append(test_loss)

        print(f'{repeat+1} train 완료')

    precision = precision_score(true_labels, predicted_labels, average='macro', zero_division=0)
    recall = recall_score(true_labels, predicted_labels, average='macro', zero_division=0)
    
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"Train Loss: {train_loss:.4f}")

    # learning curve 저장
    plt.figure()
    plt.plot(range(1, train_repeat + 1), train_loss_list, label="Train Loss")
    plt.plot(range(1, train_repeat + 1), test_loss_list, label="Test Loss")
    plt.title(f"Learning Curve - {test['name']}")
    plt.xlabel("Repeat")
    plt.ylabel("Loss")
    plt.legend()
    out_png = os.path.join("results", f"learning_curve_{test['name']}.png")
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()

    # 모델 저장
    learned_data = {
        'weights': model.state_dict(),
        'label': full_dataset.classes, 
        'num': num_classes,
        'model_type': 'resnet34' if 'ResNet34' in test['name'] else 'resnet18'
    }
    learned_path = f"{test['name']}.pth"
    torch.save(learned_data, learned_path)

print("\ntraining 완료")