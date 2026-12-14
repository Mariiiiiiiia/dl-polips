# Сегментация полипов: U-Net, SegFormer и Segment Anything

Бинарная сегментация полипов на эндоскопических снимках (`Kvasir-SEG`, 1 000 пар) и оценка переноса на внешний датасет (`CVC-ClinicDB`, 612 пар).

В работе сравниваются три семейства моделей:
- **Свёрточные сети (CNN, энкодер ResNet34):** `U-Net` (базовая архитектура со skip connections), `U-Net++` (плотные вложенные skip connections, из доп. литературы) и `DeepLabV3+` (многомасштабные свёртки ASPP).
- **Трансформер:** `SegFormer (MiT-B2)` - иерархический трансформер с лёгким декодером (из доп. литературы).
- **Фундаментальные модели:** `SAM`, `SAM 2` и медицинская адаптация `MedSAM` (сегментация объекта по заданной подсказке).

- **Обученные веса всех экспериментов (Hugging Face):** [Mariiiiiiiia/polyp-segmentation-weights](https://huggingface.co/Mariiiiiiiia/polyp-segmentation-weights)
- **Источники и исходные реализации:** [docs/LITERATURE.md](docs/LITERATURE.md)

---

## Основные результаты

### 1. Автоматические модели и абляции (Kvasir test, n=100 / перенос CVC-ClinicDB, n=612)

<table>
  <thead>
    <tr>
      <th>Ноутбук</th>
      <th>Модель</th>
      <th>Kvasir Dice</th>
      <th>Kvasir IoU</th>
      <th>CVC Dice</th>
      <th>CVC IoU</th>
      <th>Вывод</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="experiments/02_unet/02_train_unet.ipynb">02_unet</a></td>
      <td><code>unet_n800_s42</code> (baseline: ImageNet, norm, <code>wd=1e-4</code>)</td>
      <td align="right">0.879</td>
      <td align="right">0.815</td>
      <td align="right">0.820</td>
      <td align="right">0.745</td>
      <td>Базовый ориентир</td>
    </tr>
    <tr>
      <td rowspan="4"><a href="experiments/02b_training_factors/02b_training_factors.ipynb">02b_training_factors</a></td>
      <td><code>unet_wd1e2</code> (<code>weight_decay=1e-2</code>)</td>
      <td align="right">0.874</td>
      <td align="right">0.810</td>
      <td align="right">0.836</td>
      <td align="right">0.761</td>
      <td>Усиленная L2-регуляризация улучшает обобщение</td>
    </tr>
    <tr>
      <td><code>unet_no_norm</code> (<code>[0, 1]</code> без mean/std)</td>
      <td align="right">0.872</td>
      <td align="right">0.805</td>
      <td align="right">0.827</td>
      <td align="right">0.751</td>
      <td>BatchNorm компенсирует отсутствие нормализации входа</td>
    </tr>
    <tr>
      <td><code>unet_no_wd</code> (<code>weight_decay=0</code>)</td>
      <td align="right">0.850</td>
      <td align="right">0.786</td>
      <td align="right">0.812</td>
      <td align="right">0.731</td>
      <td>Отключение L2-регуляризации ухудшает оба теста</td>
    </tr>
    <tr>
      <td><code>unet_scratch</code> (случайная инициализация)</td>
      <td align="right">0.823</td>
      <td align="right">0.738</td>
      <td align="right">0.685</td>
      <td align="right">0.582</td>
      <td>Предобученная инициализация критична для переноса</td>
    </tr>
    <tr>
      <td rowspan="7"><a href="experiments/03_ablations/03_train_ablations.ipynb">03_ablations</a></td>
      <td><code>segformer_b2</code> (SegFormer MiT-B2)</td>
      <td align="right">0.887</td>
      <td align="right">0.826</td>
      <td align="right">0.862</td>
      <td align="right">0.784</td>
      <td>Трансформер превосходит все CNN на переносе</td>
    </tr>
    <tr>
      <td><code>deeplab</code> (DeepLabV3+)</td>
      <td align="right">0.886</td>
      <td align="right">0.821</td>
      <td align="right">0.839</td>
      <td align="right">0.758</td>
      <td>Лучшая из классических CNN-архитектур</td>
    </tr>
    <tr>
      <td><code>unet_boundary</code> (loss с весом на границе)</td>
      <td align="right">0.878</td>
      <td align="right">0.815</td>
      <td align="right">0.838</td>
      <td align="right">0.757</td>
      <td>Усиление границ в loss улучшает перенос</td>
    </tr>
    <tr>
      <td><code>unet_strong</code> (сильные аугментации)</td>
      <td align="right">0.873</td>
      <td align="right">0.809</td>
      <td align="right">0.829</td>
      <td align="right">0.751</td>
      <td>Сильные аугментации улучшают перенос</td>
    </tr>
    <tr>
      <td><code>unet_glare_inpaint</code> (inpainting бликов до сети)</td>
      <td align="right">0.858</td>
      <td align="right">0.792</td>
      <td align="right">0.804</td>
      <td align="right">0.722</td>
      <td>Затирание бликов на входе портит текстуру слизистой</td>
    </tr>
    <tr>
      <td><code>unet_noaug</code> (без аугментаций)</td>
      <td align="right">0.865</td>
      <td align="right">0.799</td>
      <td align="right">0.775</td>
      <td align="right">0.697</td>
      <td>Без аугментаций модель переобучается под исходный домен</td>
    </tr>
    <tr>
      <td><code>unetpp</code> (U-Net++)</td>
      <td align="right">0.858</td>
      <td align="right">0.790</td>
      <td align="right">0.719</td>
      <td align="right">0.625</td>
      <td>Уступает U-Net и хуже обобщается на CVC</td>
    </tr>
    <tr>
      <td><a href="experiments/07_postprocessing/07_select_postprocessing.ipynb">07_postprocessing</a></td>
      <td><b><code>final</code> (SegFormer + TTA + порог 0.6 + фильтр)</b></td>
      <td align="right"><b>0.896</b></td>
      <td align="right"><b>0.841</b></td>
      <td align="right"><b>0.869</b></td>
      <td align="right"><b>0.793</b></td>
      <td><b>Лучшее автоматическое решение</b></td>
    </tr>
  </tbody>
</table>

![Сравнение моделей: Kvasir test vs перенос CVC-ClinicDB](experiments/08_final_evaluation/models_transfer_comparison.png)

### 2. SAM, MedSAM, SAM 2 и кривая обучения

Фундаментальные модели (`SAM`, `SAM 2`, `MedSAM`) умеют выделять любой объект на изображении, поэтому им нужна **подсказка (prompt)** - какой именно объект сегментировать: точка внутри полипа (из разметки GT), прямоугольная рамка из разметки (рамка GT) или автоматическая рамка, предсказанная моделью `U-Net`.

| Ноутбук | Модель и подсказка | Kvasir Dice | CVC Dice |
|---|---|---:|---:|
| [04_prompts](experiments/04_prompts/04_prompt_baselines.ipynb) | `SAM` (точка GT) | 0.522 | 0.441 |
| [04_prompts](experiments/04_prompts/04_prompt_baselines.ipynb) | `SAM 2` (точка GT) | 0.694 | 0.727 |
| [04_prompts](experiments/04_prompts/04_prompt_baselines.ipynb) | `SAM` (рамка GT) | 0.887 | 0.894 |
| [04_prompts](experiments/04_prompts/04_prompt_baselines.ipynb) | `SAM 2` (рамка GT) | 0.950 | 0.939 |
| [04_prompts](experiments/04_prompts/04_prompt_baselines.ipynb) | `MedSAM` (рамка GT) | 0.969 | 0.942 |
| [05_sam_decoder](experiments/05_sam_decoder/05_finetune_sam.ipynb) | Дообученный `SAM` (`n=800`, рамка GT) | 0.948 | 0.918 |
| [05_sam_decoder](experiments/05_sam_decoder/05_finetune_sam.ipynb) | Дообученный `SAM` (`n=800`, рамка U-Net) | 0.844 | 0.788 |

Кривая обучения по объёму разметки (`n = 10, 50, 200, 800`, [06_learning_curve](experiments/06_learning_curve/06_learning_curve.ipynb)): с рамкой из разметки дообученный SAM даёт высокое качество уже на 10 снимках, тогда как U-Net сильно отстаёт. Если рамку строит сам U-Net, SAM зависит от точности детекции и при `n ≥ 200` уступает U-Net.

![Кривая обучения U-Net и SAM](experiments/08_final_evaluation/learning_curve_test.png)

### 3. Постобработка, анализ ошибок и обратный перенос

- **TTA и постобработка** ([07_postprocessing](experiments/07_postprocessing/07_select_postprocessing.ipynb)): основной прирост дают **TTA (Test-Time Augmentation)** - усреднение предсказаний на исходном кадре и его отражениях при инференсе - и подбор порога бинаризации (`0.5 → 0.6`). Фильтрация мелких компонент и дозаполнение отверстий не ухудшают маску, а доращивание границ (`grow`, `guided`) на сильной модели добавляет ложные срабатывания.
- **Ошибки и обратный перенос** ([09_error_analysis](experiments/09_error_analysis/09_error_analysis.ipynb), [10_reverse_transfer](experiments/10_reverse_transfer/10_reverse_transfer.ipynb)): хуже всего сегментируются кадры с несколькими полипами (`0.795` на Kvasir, `0.762` на CVC). При обучении на CVC и переносе на Kvasir качество падает сильнее (`0.715`), чем при переносе Kvasir → CVC (`0.820`).

![Влияние инициализации, нормализации и регуляризации](experiments/02b_training_factors/training_factors_comparison.png)

![Срезы ошибок и асимметрия переноса](experiments/09_error_analysis/error_slices_and_reverse_transfer.png)

---

## Структура репозитория

```text
polyp_seg/       общий модуль: данные, CNN/SegFormer, SAM/MedSAM/SAM 2, постобработка, метрики, обучение
experiments/     12 папок экспериментов (00..10 + 02b): в каждой - ноутбук с логами, таблицы и графики
tests/           unit-тесты (запускаются без GPU и весов)
docs/            список литературы (LITERATURE.md)
requirements.txt зависимости Python
```

## Установка и воспроизведение

```bash
pip install -r requirements.txt
pytest -v
```

Для моделей SAM / SAM 2 дополнительно устанавливаются `segment-anything` и `sam2`. Данные (`Kvasir-SEG`, `CVC-ClinicDB`) и базовые чекпойнты (`SAM ViT-B`, `MedSAM`, `SAM 2.1 Small`) скачиваются по ссылкам из [docs/LITERATURE.md](docs/LITERATURE.md), а обученные веса всех экспериментов доступны на [Hugging Face](https://huggingface.co/Mariiiiiiiia/polyp-segmentation-weights).
