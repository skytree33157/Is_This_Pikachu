from xml.parsers.expat import model

import torch
import torch.nn as nn
from torchvision import models
import streamlit as st
from PIL import Image
import os

top_k=5

def load_model(select_pth):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data=torch.load(select_pth, map_location=device)

    num_classes = train_data['num']
    class_names = train_data['label']
    model_type=train_data.get('model_type', 'resnet18')

    if model_type=='resnet34':
        model = models.resnet34(weights=None)
        weights = models.ResNet34_Weights.DEFAULT
    else:
        model=models.resnet18(weights=None)
        weights = models.ResNet18_Weights.DEFAULT

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(train_data['weights'])
    model=model.to(device)
    model.eval()

    preprocess = weights.transforms()
    
    return model, class_names, preprocess, device

# 원하는 모델 선택
#select_pth='train_data/ResNet18_Pretrained_All_Train.pth'
#select_pth='train_data/ResNet18_Pretrained_Freeze.pth'
#select_pth='train_data/ResNet18_Scratch.pth'
select_pth='train_data/ResNet34_Pretrained_All_Train.pth'

model, class_names, preprocess, device = load_model(select_pth)
    



st.title('Is this Pikachu?')

upload_file = st.file_uploader('사진을 업로드하세요', type=["jpg", "jpeg", "png", "webp"])

if st.button('실행'):
    if upload_file is not None:
        
        upload_img, train_img = st.columns(2)

        image = Image.open(upload_file).convert('RGB')
        with upload_img:
            st.subheader('업로드한 사진')
            st.image(image, use_container_width=True)
            
        input_batch = preprocess(image).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(input_batch)
            prob = torch.softmax(outputs, dim=1)
            top_prob, top_indices = torch.topk(prob, top_k)
            
            predicted_idx = top_indices[0][0].item()
            predicted_name = class_names[predicted_idx]

        st.success(f'이 포켓몬은 **{predicted_name}**입니다')

        st.write('Top 5 예측:')
        for rank, (prob, idx) in enumerate(zip(top_prob[0].cpu().tolist(), top_indices[0].cpu().tolist())):
            st.write(f"- {rank+1}: {class_names[idx]} ({prob*100:.2f}%)")
      
        with train_img:
            st.subheader(f'예측한 사진')
            target_dir = os.path.join('PokemonData', predicted_name)
            
            if os.path.exists(target_dir):
                valid_exts = ('.jpg', '.jpeg', '.png', '.webp')
                images = [f for f in os.listdir(target_dir) if f.lower().endswith(valid_exts)]
                predict_img = os.path.join(target_dir, images[0])
                predict_img = Image.open(predict_img)
                st.image(predict_img, use_container_width=True)
            else:
                st.error('해당 포켓몬의 이미지를 찾을 수 없습니다')
    else:
        st.warning('사진을 업로드하세요')