# Лабораторная работа №2 — методы численной оптимизации

## Структура

- `realization/functions.py` — целевые функции, градиенты, Гессианы, невязки и модель МНК.
- `realization/methods.py` — алгоритмы оптимизации.
- `realization/steps.py` — стратегии выбора длины шага.
- `realization/config.py` — общие настройки.
- `realization/plots.py` — графики и печать таблиц в консоль.
- `tasks/task_1.py` — задание 1.
- `tasks/task_2.py` — задание 2.
- `tasks/task_3.py` — задание 3.
- `tasks/task_4.py` — задание 4.
- `tasks/jacov_task.py` — задача Якова (задание 5).
- `results/` — графики текущего полного запуска.
- `main.py` — единая точка запуска.

`__init__.py` не используется: каталоги `realization` и `tasks` работают как namespace packages.

## Установка

```bash
python -m pip install -r requirements.txt
```

## Запуск всей лабораторной

Из корневой папки проекта:

```bash
python main.py
```

При полном запуске папка `results/` очищается перед выполнением, после чего в неё записываются новые графики.

## Запуск отдельного задания

```bash
python main.py --task 1
python main.py --task 2
python main.py --task 3
python main.py --task 4
python main.py --task jacov
```

При запуске отдельного задания старые результаты не удаляются.

Настройка отображения графиков находится в `realization/config.py` (`SHOW_PLOTS`).
