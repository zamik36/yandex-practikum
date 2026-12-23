# Спринт 4 · Практика 3 · Behavior Cloning

**[Итоговый отчёт и две сводные таблицы](RESULTS.md)** · [Excel](logs/lesson6/rollout_results.xlsx) · [Все файлы релиза](https://github.com/zamik36/yandex-practikum/releases/tag/sprint4)

## Быстрая проверка

1. Скачайте [sprint4-review.zip](https://github.com/zamik36/yandex-practikum/releases/download/sprint4/sprint4-review.zip) и распакуйте в пустой каталог. Внутри есть итоговый код, сцена MuJoCo, тесты, отчёты, логи, два `best.pt` и опорная RL-политика. Для инференса обучающие наборы не нужны.
2. Откройте терминал в распакованной папке `sprint4`. В Windows используйте Git Bash или WSL2. Соберите образ и запустите отдельный контейнер. Для CPU замените `Dockerfile` на `Dockerfile.cpu`, а `--gpus all` на `-e MUJOCO_GL=osmesa`.

```bash
docker build -t sprint4-check -f environment/Dockerfile .
project_dir="$PWD"
if [[ "$OSTYPE" == msys* ]]; then
    export MSYS_NO_PATHCONV=1
    project_dir="$(cygpath -m "$PWD")"
fi
docker run --rm -it --gpus all --ipc=host -v "$project_dir:/workspace" -w /workspace sprint4-check bash
```

3. Выполните в контейнере тесты и инференс. Для короткой проверки достаточно заменить `--episodes 50` на `--episodes 1`.

```bash
pytest -q tests/
python3 inference.py --checkpoint logs/bc_1k/checkpoints/best.pt --model bc --episodes 50 --seed 999
python3 inference.py --checkpoint logs/bc_10k/checkpoints/best.pt --model bc --episodes 50 --seed 999
python3 inference.py --checkpoint checkpoints/rl_expert.pt --model rl --episodes 50 --seed 999
```

Первый эпизод в исходных запусках завершился успехом за 67, 56 и 26 шагов соответственно. Эти результаты воспроизвелись при проверке архива в GPU-контейнере без сети. Сборка образа требует доступа в интернет. При загрузке полного чекпоинта в версии для сдачи отключена повторная загрузка начальных весов ResNet-18. Обучение с нуля по-прежнему использует предобученный энкодер.

Для экспериментов с условиями среды доступны [параметры симуляции и сброса](env.py) и [сцена MuJoCo](assets/scene.xml). Чтобы сохранить сопоставимость, применяйте одно и то же изменение ко всем политикам и оставляйте одинаковый seed. Для графического рабочего стола и TensorBoard используйте [скрипт запуска](scripts/run_container.sh) из этой папки в отдельном окружении Practice 3.

## Если проект получен через git clone

Архивы из [релиза sprint4](https://github.com/zamik36/yandex-practikum/releases/tag/sprint4) распаковываются непосредственно в `sprint4/`. В Git уже есть журналы TensorBoard и [RL-эксперт](checkpoints/rl_expert.pt).

| Архив | Содержимое | Назначение |
|---|---|---|
| [bc_1k.zip](https://github.com/zamik36/yandex-practikum/releases/download/sprint4/bc_1k.zip) | `logs/bc_1k/checkpoints/{best,last}.pt` | Локальное обучение, эпохи 95 и 100 |
| [bc_10k.zip](https://github.com/zamik36/yandex-practikum/releases/download/sprint4/bc_10k.zip) | `logs/bc_10k/checkpoints/{best,last}.pt` | Готовая модель курса, эпохи 97 и 100 |
| [train_1k-eval.zip](https://github.com/zamik36/yandex-practikum/releases/download/sprint4/train_1k-eval.zip) | `dataset/train_1k`, `dataset/eval` | Локально собранные 1 000 обучающих и 200 проверочных эпизодов |
| [train_10k.zip](https://github.com/zamik36/yandex-practikum/releases/download/sprint4/train_10k.zip) | `dataset/train_10k` | 10 000 демонстраций из комплекта курса |

После распаковки обоих архивов весов команда `sha256sum -c checkpoints.sha256` проверит все пять файлов. В архиве для быстрой проверки доступны три из них, для них используйте `sha256sum -c --ignore-missing checkpoints.sha256`.

## Код и отчёты

| Этап | Реализация | Результат |
|---|---|---|
| Запись и разбор одного эпизода | [teleop.py](teleop.py), [visualize_episode.py](visualize_episode.py) | [Кадры, действия и проверка успеха](logs/lesson3/report.md) |
| Сбор демонстраций | [collect_data.py](collect_data.py) | [Проверка записей LeRobot и разделения выборок](logs/lesson4/report.md) |
| Обучение | [train_bc.py](train_bc.py), [model.py](model.py) | [Сравнение ошибок, гипотеза о SR](logs/lesson5/report.md) |
| Инференс | [inference.py](inference.py), [rollout_diagnostics.py](rollout_diagnostics.py) | [Оценка 150 эпизодов, ответы и выводы](logs/lesson6/report.md) |

Основа проекта — [Practice 3 Яндекс Практикума](https://sourcecraft.dev/practicum/ap-physiclaai-3), ревизия `ac5cd20`. В работе реализованы визуализация эпизода, запись данных LeRobot, шаг обучения и цикл управления по изображению. Дополнительно подготовлены режим телеуправления `--xyz`, кеширование данных и скрипты проверки результатов. Опорная политика поставляется с проектом. Датасет и обученная модель для 10 000 эпизодов взяты из [материалов курса](https://disk.yandex.ru/d/0mJcJ3Gsg9hiwQ). Модель робота Franka Panda происходит из [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda), [лицензия Apache 2.0](assets/LICENSE). Сцена и камера адаптированы в проекте курса.
