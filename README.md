# SkinCheck
ML-based skin lesion assessment — educational project

# SkinCheck

Веб-приложение для предварительной оценки кожных образований по фотографиям с помощью нейронной сети.

## Приложение

https://skincheck-ml.streamlit.app/

Пользователь загружает фотографию и получает один из трёх результатов:

- Низкая степень настороженности.
- Неопределённый результат.
- Рекомендуется консультация дерматолога.

## Реализация

Модель ResNet18 обучена на датасете [PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1).

Технологии: Python, PyTorch, Streamlit, Google Colab.

## Структура проекта

- `skin_lesions.ipynb` — исследование данных, обучение и тестирование модели.
- `app.py` — код веб-приложения.
- `config.json` — пороги классификации.
- `requirements.txt` — зависимости.
- Releases — веса обученной модели.

## Запуск

```bash
pip install -r requirements.txt
streamlit run app.py
```



Приложение является учебным прототипом, не проходило клиническую валидацию и не предназначено для медицинской диагностики
