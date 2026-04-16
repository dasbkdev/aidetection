# Violence Detection in Video

PyTorch модель для классификации видеоклипов на два класса: насилие и не насилие.

## Результаты

Обучена на датасете [Real Life Violence Situations Dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) (2000 видео, 1000 на каждый класс).

После 20 эпох обучения на валидационной выборке (400 видео):

| Класс       | Precision | Recall | F1-score | Support |
|-------------|-----------|--------|----------|---------|
| NonViolence | 0.94      | 0.96   | 0.95     | 200     |
| Violence    | 0.96      | 0.94   | 0.95     | 200     |
| **Accuracy**|           |        | **0.95** | **400** |

Матрица ошибок сохранена в `confusion_matrix.png`.

Инференс на реальных видео с YouTube также показывает корректные предсказания с высокими значениями уверенности.

## Архитектура модели

Используется **R3D-18** — 3D свёрточная сеть, предобученная на Kinetics-400. Выбор обусловлен тем, что модель уже понимает движение и действия людей, поэтому дообучение на детекцию насилия логично и даёт хороший результат. VideoMAE и SlowFast дают чуть лучшую точность, но R3D-18 оптимальна по соотношению качество/ресурсы — обучается на GPU с 4–6 ГБ видеопамяти без ошибок OOM.

Поверх backbone добавлена кастомная классификационная голова на два класса.

## Обучение

Процесс разбит на две фазы:

**Фаза 1 (эпохи 1–7).** Заморожен весь backbone, обучаются только классификационная голова и последний свёрточный блок. Это позволяет новым слоям адаптироваться, не разрушая предобученные веса.

**Фаза 2 (эпохи 8–20).** Все слои разморожены и обучаются совместно с уменьшенным learning rate по cosine-расписанию.

Дополнительные детали реализации:
- Mixed precision (AMP) включён на всё время обучения — снижает потребление памяти ~вдвое и ускоряет обучение
- Аугментации: случайный горизонтальный флип и color jitter
- Label smoothing 0.1 в функции потерь
- Gradient clipping для стабильности обучения

## Разбивка датасета

2000 видео разбиты в соотношении 80/20: 1600 для обучения, 400 для валидации. Оба класса сбалансированы.

## Стек

- Python 3.10
- PyTorch 2.2
- torchvision
- OpenCV (загрузка видео)
- safetensors (экспорт модели)
- poetry (управление зависимостями)

## Установка

```bash
poetry install
poetry run pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Использование

**Подготовка датасета** (указать путь к распакованному архиву с Kaggle):

```bash
python prepare_dataset.py --src "Real Life Violence Dataset"
```

**Обучение:**

```bash
poetry run python train.py --data_dir ./data --epochs 20 --batch_size 4
```

**Оценка на валидационной выборке:**

```bash
poetry run python evaluate.py --data_dir ./data --checkpoint checkpoints/best.pt
```

**Предсказание для одного видео:**

```bash
poetry run python inference.py --video path/to/video.mp4
```

**Экспорт весов в safetensors:**

```bash
poetry run python export.py
```

**Тест на реальных видео с YouTube:**

```bash
poetry run python download_test_videos.py
poetry run python test_real_world.py
```

## Файлы проекта

| Файл | Описание |
|------|----------|
| `prepare_dataset.py` | Разбивает сырые данные с Kaggle на папки `train` и `val` |
| `data/dataset.py` | Загрузчик видео с аугментациями |
| `models/model.py` | R3D-18 с кастомной классификационной головой |
| `train.py` | Двухфазный цикл обучения с AMP и cosine-расписанием LR |
| `evaluate.py` | Метрики на валидации и матрица ошибок |
| `inference.py` | Предсказание для одного видео с оценкой уверенности |
| `export.py` | Сохраняет веса модели в формат safetensors |
| `download_test_videos.py` | Скачивает тестовые клипы с YouTube через yt-dlp |
| `test_real_world.py` | Инференс на скачанных клипах с выводом результатов |
| `violence_classifier.safetensors` | Финальные веса обученной модели |