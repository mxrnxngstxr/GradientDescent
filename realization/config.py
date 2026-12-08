"""Единые настройки лабораторной работы."""

from tasks.jacov_task import run_jacov_task
from tasks.task_1 import run_first_task
from tasks.task_2 import run_second_task
from tasks.task_3 import run_third_task
from tasks.task_4 import run_fourth_task
from tasks.task_5 import run_pso_task

RUN_TASK_1 = True
RUN_TASK_2 = True
RUN_TASK_3 = True
RUN_TASK_4 = True
RUN_JACOV_TASK = True
RUN_PSO_TASK = True

TASKS = [
    (RUN_TASK_1, "Задание 1", run_first_task),
    (RUN_TASK_2, "Задание 2", run_second_task),
    (RUN_TASK_3, "Задание 3", run_third_task),
    (RUN_TASK_4, "Задание 4", run_fourth_task),
    (RUN_JACOV_TASK, "Задача распределения времени", run_jacov_task),
    (RUN_PSO_TASK, "Метод роя частиц", run_pso_task),
]
