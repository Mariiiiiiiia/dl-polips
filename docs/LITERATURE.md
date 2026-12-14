# Литература и исходные реализации

## Ссылки из задания

| Источник | Описание |
|---|---|
| [Kvasir-SEG · официальный источник](https://datasets.simula.no/kvasir-seg/) · [статья](https://arxiv.org/abs/1911.07069) | Основной датасет (1 000 пар), разбиение `train/val/test` |
| [U-Net · Ronneberger et al.](https://arxiv.org/abs/1505.04597) · [SMP](https://github.com/qubvel-org/segmentation_models.pytorch) | Архитектуры `U-Net`, `U-Net++`, `DeepLabV3+`, `SegFormer` |
| [SAM · Kirillov et al.](https://arxiv.org/abs/2304.02643) · [код и веса](https://github.com/facebookresearch/segment-anything) | Базовый `SAM ViT-B` (zero-shot и дообучение декодера масок) |
| [NielsRogge Transformers Tutorials · SAM](https://github.com/NielsRogge/Transformers-Tutorials/tree/master/SAM) | Примеры работы с подсказками и обучения декодера SAM |
| [MedSAM · Ma et al.](https://arxiv.org/abs/2304.12306) · [статья](https://www.nature.com/articles/s41467-024-44824-z) · [код](https://github.com/bowang-lab/MedSAM) | Медицинские веса `SAM ViT-B`, предобработка и инференс с рамкой |
| [SAM 2 · официальный репозиторий](https://github.com/facebookresearch/sam2) | `SAM 2.1 Hiera-Small` для zero-shot сегментации с подсказками |

## Дополнительно найдено:

- **PraNet, Fan et al.** Уточнение контура полипа через reverse attention и протокол проверки переноса между датасетами (`Kvasir-SEG`, `CVC-ClinicDB` и др.). [Репозиторий](https://github.com/DengPingFan/PraNet)
- **Polyp-PVT, Dong et al.** Сегментация полипов на базе пирамидального трансформера. [Статья](https://arxiv.org/abs/2108.06932)
- **Polyp-SAM, Li et al.** Перенос и дообучение SAM для сегментации полипов на малых объёмах разметки. [Статья](https://arxiv.org/abs/2305.00293)
- **Polyp-SAM 2.** Оценка zero-shot возможностей SAM 2 на датасетах полипов при разных типах подсказок. [Статья](https://arxiv.org/abs/2408.05892)
- **SAM2-UNet, Xiong et al.** Использование Hiera-энкодера SAM 2 внутри U-Net-декодера для медицинской сегментации. [Статья](https://arxiv.org/abs/2408.08870)
- **Polyper.** Уточнение границ полипа в пограничной области. [Статья AAAI](https://ojs.aaai.org/index.php/AAAI/article/download/28274/28539)
- **PrysmNet.** Разбор бликов и низкого контраста как частых причин ошибок сегментации при колоноскопии. [Статья](https://www.nature.com/articles/s41746-026-02345-7)
- **Boundary IoU, Cheng et al.** Метрика перекрытия внутренних полос вдоль контура, чувствительная к ошибкам на границе маски. [Статья CVPR](https://arxiv.org/abs/2103.16562)
- **EndoSceneStill, Vázquez et al.** Описание происхождения `CVC-ClinicDB` и `CVC-ColonDB` из эндоскопических видеопоследовательностей. [Статья](https://onlinelibrary.wiley.com/doi/10.1155/2017/4037190)
