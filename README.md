# Physical AI · Яндекс Практикум

## Спринт 4 · Практика 3

**[Итоговый отчёт](sprint4/RESULTS.md)** · [Код и инструкция по запуску](sprint4/) · [Таблица Excel](sprint4/logs/lesson6/rollout_results.xlsx) · [Чекпоинты и датасеты](https://github.com/zamik36/yandex-practikum/releases/tag/sprint4)

Franka Panda учится переносить куб по изображению с камеры. В MuJoCo две BC-модели и опорная RL-политика прошли по 50 эпизодов с одинаковыми стартовыми условиями.

## Практика 2 — Physical AI

Результаты экспериментов с обучением робота Franka Panda для задачи PandaPickCube: перенос куба к целевой позиции.

Это комплект материалов для сдачи проекта: отчёты, таблицы, графики, пять видео инференса, журналы TensorBoard, конфиги и финальные модели. Автор: **Ilya Zametaev (zamik36)**.

## Результаты

| Эксперимент | Что изменено относительно baseline | mean_reward обучения | SR | Время обучения |
|---|---|---:|---|---|
| Baseline | Дефолтные параметры | 1373.47 | 10/10 | 23 мин 25 с |
| max_iters_500 | Число итераций: 1001 → 500 | 1325.97 | 8/10 | 13 мин 01 с |
| Опыт A: box_target_strong | `box_target`: 8.0 → 40.0 | 1004.05 | 0/10 | 24 мин 14 с |
| Опыт B: qpos_strong | `robot_target_qpos`: 0.3 → 30.0 | 4533.59 | 0/10 | 21 мин 48 с |
| Самостоятельный: box_target_zero | `box_target`: 8.0 → 0.0 | 616.42 | 0/10 | 24 мин 51 с |

[Полная таблица наблюдений](assets/readings/observations.md) содержит точные изменения кода, команды запуска, изменения обеих метрик относительно baseline и наблюдения за поведением.

SR измерен на десяти эпизодах: успех означает расстояние от куба до цели меньше 0.05 м в конце эпизода. Подъём куба выше 0.2 м — вспомогательный показатель захвата. Числа в столбце mean_reward взяты из обучения, а не из инференса.

## Видео

Все записи находятся в [assets/videos](assets/videos), в каждой — десять эпизодов.

| Видео | Что наблюдается |
|---|---|
| [Baseline](assets/videos/baseline.mp4) | Захват и доставка куба, SR=10/10 |
| [max_iters_500](assets/videos/max_iters_500.mp4) | Захват в 10/10 эпизодах, доставка в 8/10 |
| [Опыт A: box_target=40](assets/videos/box_target_strong.mp4) | Подходит к кубу, но не поднимает и не доставляет его |
| [Опыт B: robot_target_qpos=30](assets/videos/qpos_strong.mp4) | Практически сохраняет стартовую позу, SR=0/10 |
| [Самостоятельный: box_target=0](assets/videos/box_target_zero.mp4) | Подходит и сдвигает куб по поверхности без успешной доставки |

Если GitHub не воспроизводит MP4 на странице файла, скачайте его кнопкой **Download raw file**. Контактные листы кадров приведены в отчётах.

## Отчёты по урокам

1. [Фиксация baseline и сводная таблица](assets/readings/observations.md).
2. [Урок 4: уменьшение числа итераций](assets/readings/scale_comparison/comparison.md).
3. [Урок 5: изменение награды — опыты A и B](assets/readings/reward_comparison/comparison.md).
4. [Урок 6: сравнение четырёх запусков](assets/readings/experiment_summary.md).
5. [Урок 7: самостоятельный эксперимент и проверка гипотезы](assets/readings/box_target_zero/report.md).

Предварительная [гипотеза самостоятельного опыта](assets/readings/box_target_zero/hypothesis.md) сохранена без изменения байтов. [Запись регистрации](training/analysis/box_target_zero/preregistration.json) содержит время до запуска, контрольную сумму и заранее выбранные критерии: снижение mean_reward минимум на 20% и SR не выше 3/10. Получены снижение на 55.12% и SR=0/10; оба критерия выполнены для этого запуска.

## Графики

![Сравнение четырёх запусков](assets/images/experiment_summary.png)

![Кривые baseline и модификаций награды](assets/images/reward_comparison/learning_comparison.png)

![Самостоятельный опыт: исключение box_target](assets/images/box_target_zero/learning_comparison.png)

## Логи, конфиги и модели

Для каждого варианта в `training/<имя>/` находятся конфиг PPO, TensorBoard-события, журнал обучения, журнал инференса и финальный чекпоинт.

| Запуск | Материалы | Финальная модель |
|---|---|---|
| Baseline | [training/baseline](training/baseline) | [model_1000.pt](training/baseline/model_1000.pt) |
| max_iters_500 | [training/max_iters_500](training/max_iters_500) | [model_499.pt](training/max_iters_500/model_499.pt) |
| box_target_strong | [training/box_target_strong](training/box_target_strong) | [model_1000.pt](training/box_target_strong/model_1000.pt) |
| qpos_strong | [training/qpos_strong](training/qpos_strong) | [model_1000.pt](training/qpos_strong/model_1000.pt) |
| box_target_zero | [training/box_target_zero](training/box_target_zero) | [model_1000.pt](training/box_target_zero/model_1000.pt) |

В [training/analysis](training/analysis) сохранены численные метрики JSON, исходные точки CSV, результаты эпизодов, версии окружения и снимки кода анализа. [Манифест артефактов](training/artifacts_manifest.json) содержит SHA-256 и исходные имена перенесённых файлов.

```text
assets/readings/  Отчёты уроков, таблица наблюдений и исходная гипотеза
assets/images/    Графики и кадры инференса
assets/videos/    Пять записей по десять эпизодов
training/        Логи, конфиги, TensorBoard, финальные модели и данные анализа
```

## Условия и происхождение данных

Обучение выполнялось с PPO / RSL-RL в MuJoCo Playground на RTX 5070 Ti. Число сред — 4096; лимит итераций — 1001, кроме отдельного `max_iters_500`. В каждом опыте менялся один параметр; начальный learning_rate — 0.001, seed обучения — 1. Оценка: seed=42, без дополнительного шума наблюдений и без переопределения позиций куба.

Baseline взят из ранее завершённого `my_first_run`; его артефакты переиспользованы без нового обучения под именем baseline. Точная исходная команда не сохранилась, поэтому команда baseline в отчётах служит для воспроизведения. `max_iters_500` — отдельное обучение с нуля, а не промежуточный чекпоинт baseline.

Команды и скрипты в отчётах относятся к исходному учебному клону Practice_1. Здесь опубликованы материалы экспериментов; пути к самим артефактам в ссылках приведены к структуре этого репозитория. `train_snapshot.py` и `train_original.py` сохранены как свидетельства конфигурации и исходного кода запусков, а не как отдельное приложение для обучения.

Для просмотра TensorBoard по опубликованным событиям:

```bash
tensorboard --logdir training/ --bind_all
```

## Вывод

Сокращение числа итераций уменьшило время на 44.41%, при этом mean_reward и SR снизились согласованно. Усиление `box_target` до 40.0 в выполненном запуске не дало ожидаемого улучшения: рука подходила к кубу без доставки. Увеличение `robot_target_qpos` подняло mean_reward примерно в 3.30 раза, но дало SR=0/10 — оптимизировалось сохранение позы. Обнуление `box_target` также привело к SR=0/10 и согласовалось с заранее записанной гипотезой.

При разных весах награды mean_reward не является общей шкалой качества PickCube; для проверки доставки используются SR и наблюдения поведения. Результаты относятся к одному завершённому обучению на вариант и десяти оценочным эпизодам, без оценки разброса по нескольким seed. Неудачные результаты сохранены как результаты экспериментов.
