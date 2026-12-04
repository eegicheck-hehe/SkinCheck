
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json
from pathlib import Path
import urllib.request
BASE_DIR = Path(__file__).parent

device = torch.device('cpu')

# Загрузка порогов
with open(BASE_DIR / 'config.json') as file:
    config = json.load(file)

low_threshold = config['low_threshold']
high_threshold = config['high_threshold']


# Загрузка обученной модели
@st.cache_resource
def load_model():
    model_path = BASE_DIR / 'model.pth'

    if not model_path.exists():
        url = (
            'https://github.com/eegicheck-hehe/SkinCheck/'
            'releases/download/v1.0/model.pth'
        )

        urllib.request.urlretrieve(url, model_path)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(512, 1)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model


model = load_model()


# Предобработка изображения
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Определение категории
def get_category(probability):
    if probability < low_threshold:
        return 'Низкая степень настороженности'
    elif probability < high_threshold:
        return 'Неопределённый результат'
    else:
        return 'Рекомендуется консультация дерматолога'


# Анализ фотографии
def predict_image(image):
    image = image.convert('RGB')
    image = test_transform(image)
    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        probability = torch.sigmoid(output).item()

    return get_category(probability)

# Настройки страницы
st.set_page_config(
    page_title='SkinCheck',
    page_icon='🔬',
    layout='centered'
)

st.title('SkinCheck')
st.header('Оценка кожных образований')

st.info(
    'Учебный прототип для демонстрации работы '
    'модели машинного обучения. Не предназначен '
    'для самостоятельной медицинской диагностики.'
)

st.write(
    'Загрузите фотографию кожного образования '
    'для анализа с помощью нейронной сети.'
)

# Загрузка фотографии
uploaded_file = st.file_uploader(
    'Выберите фотографию',
    type=['jpg', 'jpeg', 'png']
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert('RGB')

    except (OSError, ValueError):
        st.error('Не удалось открыть изображение. Загрузите другой файл.')
        st.stop()

    st.image(
        image,
        caption='Загруженная фотография',
        width=350
    )

    if st.button('Анализировать изображение', type='primary'):

        with st.spinner('Выполняется анализ...'):
            category = predict_image(image)

        st.subheader('Результат анализа')

        if category == 'Низкая степень настороженности':

            st.success(category)

            st.write(
                'Модель отнесла изображение к категории '
                'низкой настороженности. Это не исключает '
                'наличие опасного образования. '
                'При наличии сомнений обратитесь к дерматологу.'
            )

        elif category == 'Неопределённый результат':

            st.warning(category)

            st.write(
                'Модель не смогла однозначно классифицировать '
                'изображение. Рекомендуется обратиться '
                'к дерматологу.'
            )

        else:

            st.error(category)

            st.write(
                'Модель отнесла изображение к категории '
                'повышенной настороженности. '
                'Рекомендуется консультация дерматолога.'
            )

st.divider()

st.caption(
    'Результат не является медицинским диагнозом '
    'и не заменяет консультацию специалиста '
    'или регулярные профилактические осмотры.'
)

st.caption(
    'Модель имеет ограничения, в частности '
    'недостаточную надёжность распознавания меланомы. '
    'Клиническая валидация не проводилась.'
)
