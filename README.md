# Влияние длительности перекрытия обзора на точность прогноза положения пешехода

Код воспроизводит эксперименты статьи на траекториях ETH и Hotel, внешнюю проверку на Zara1 и проверку по наблюдениям из видео ETH.

## Файлы репозитория

| Файл | Назначение |
| --- | --- |
| [`reproduce.py`](reproduce.py) | Три основных эксперимента на ETH и Hotel: модель постоянной скорости, варианты перцептрона и сравнение окон оценки скорости. |
| [`p90.py`](p90.py) | Расчёт 90-го процентиля ошибки по CSV третьего эксперимента. |
| [`validate.py`](validate.py) | Внешняя проверка на Zara1 и повторное обучение перцептрона с пятью инициализациями на ETH и Hotel. |
| [`camera_check.py`](camera_check.py) | Детекция и сопровождение в видео ETH, сопоставление с разметкой и парное сравнение прогнозов. |
| [`run_offline.py`](run_offline.py) | Проверка пяти исходных файлов по SHA-256, установка библиотек из локальных пакетов и запуск всех этапов по порядку. |
| [`run.cmd`](run.cmd), [`run.sh`](run.sh) | Запуск из автономного архива на Windows и на macOS или Linux соответственно. |
| [`eth.txt`](eth.txt), [`hotel.txt`](hotel.txt), [`zara1.txt`](zara1.txt) | Исходные текстовые координаты траекторий для основных опытов и внешней проверки. |
| [`requirements.txt`](requirements.txt) | Зафиксированные версии NumPy, SciPy и scikit-learn для ручного запуска. |
| [`requirements-offline.txt`](requirements-offline.txt) | Полный список версий для автономного запуска, включая OpenCV и транзитивные зависимости. |

## Автономный запуск из архива

Распакуйте `SMZ_offline.zip`, приложенный к работе. Архив содержит данные, видео и калибровку ETH, переносимый Python 3.12 в `runtime/`, локальные пакеты в `wheels/` и контрольные результаты. После распаковки для запуска интернет не нужен. Для ручного запуска из клона GitHub воспользуйтесь разделом ниже.

| Платформа | Команда из распакованной папки |
| --- | --- |
| Windows 10/11 x64 | `.\run.cmd` в PowerShell или `run.cmd` в cmd |
| macOS 14+ на Apple Silicon | `sh run.sh` |
| Linux x64 с glibc 2.28+ | `sh run.sh` |

Аргумент `--check` проверяет исходные файлы по контрольным суммам и завершает запуск до установки библиотек и расчётов. Аргумент `--output <папка>` меняет каталог новых результатов. Без него результаты записываются в `rerun_offline/` рядом со скриптами. Полный запуск проверен на Linux x64, где CSV и JSON совпали с контрольными файлами. Windows и macOS подготовлены для запуска, но отдельно не тестировались.

## Ручной запуск из клона GitHub

Понадобится Python 3.12. Файлы `eth.txt`, `hotel.txt` и `zara1.txt` уже находятся в корне репозитория. Выполняйте команды из этой папки.

Для видеопроверки разметка [`obsmat.txt`](ewap_dataset/seq_eth/obsmat.txt) и калибровка [`H.txt`](ewap_dataset/seq_eth/H.txt) уже находятся в `ewap_dataset/seq_eth/`. Из [официального архива BIWI Walking Pedestrians](https://data.vision.ee.ethz.ch/cvl/aem/ewap_dataset_full.tgz) извлеките `seq_eth.avi` и положите его в ту же папку. Автономный архив к работе уже содержит видео по этому пути.

```sh
python -m pip install -r requirements.txt
python -m pip install opencv-python-headless==4.13.0.92
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python reproduce.py --eth eth.txt --hotel hotel.txt --output rerun/results
python p90.py rerun/results/trajectory_errors.csv > rerun/p90.csv
python validate.py --eth eth.txt --hotel hotel.txt --zara1 zara1.txt --output rerun/validation
python camera_check.py --video ewap_dataset/seq_eth/seq_eth.avi --calibration ewap_dataset/seq_eth/H.txt --annotation ewap_dataset/seq_eth/obsmat.txt --output rerun/camera_results
```

В PowerShell вместо строки `export` задайте `$env:OPENBLAS_NUM_THREADS = "1"` и `$env:OMP_NUM_THREADS = "1"`. OpenCV нужен для `camera_check.py`. Предупреждение перцептрона о достижении 160 итераций соответствует установленному лимиту обучения.

## Результаты

| Путь в папке нового запуска | Содержимое |
| --- | --- |
| `results/trajectory_errors.csv` | Ошибки отдельных прогнозов с указанием сцены, пешехода, кадра, метода и возраста наблюдения. |
| `results/summary.json` | Три основных эксперимента, сводки по сценам, парные интервалы и анализ подгрупп. |
| `p90.csv` | P90 для каждого возраста наблюдения и двух окон оценки скорости. |
| `validation/zara1_errors.csv`, `validation/zara1_summary.json` | Парные ошибки и итог внешней проверки на Zara1. |
| `validation/seed_errors.csv`, `validation/seed_summary.json` | Ошибки и сводки для пяти инициализаций перцептрона. |
| `camera_results/camera_errors.csv`, `camera_results/camera_summary.json` | Парные ошибки на видео ETH, покрытие, причины исключений, медианы, P90 и 95%-й интервал парных разностей. |

В основных CSV поля `scene`, `pedestrian_id` и `forecast_frame` идентифицируют фрагмент. `occlusion_s` — заданная длительность перекрытия, `observation_age_s` — время с последней доступной точки до момента прогноза, `error_m` — евклидова ошибка в метрах.

В `summary.json` раздел `first` описывает оценку скорости по двум точкам на 343 траекториях ETH. Разделы `pooled`, `eth`, `hotel`, `effects` и `speed_groups` описывают сравнение перцептронов с моделью постоянной скорости на 623 траекториях. Раздел `third` сравнивает оценку скорости по двум и трём точкам на тех же эпизодах. При возрасте наблюдения 2 с контрольные значения P90 составляют 1,143 м для окна 0,4 с и 0,951 м для окна 0,8 с.

На Zara1 берётся по одному допустимому фрагменту на пешехода. Окна 0,4 и 0,8 с сравниваются при возрасте последней точки 2 с и цели 0,5 с после выдачи прогноза. 95%-й интервал строится по 10 000 бутстрэп-выборкам пешеходов. Для повторного обучения на ETH и Hotel используются начальные значения 2303–2307 при одинаковых разбиениях, масках и лимите обучения.

В видеопроверке координаты берутся из детекций, проецируются на плоскость через `H.txt` и сопоставляются с эталонной разметкой. Последние пять отметок скрываются искусственно. Сравнение двух окон проведено на 55 парных фрагментах из 318 допустимых по разметке. Покрытие 17,3 % учитывается при интерпретации.


## Источники разметки

- `eth.txt` и `hotel.txt` — траектории набора BIWI Walking Pedestrians (EWAP). Источник разметки — работа Стефано Пеллегрини, Андреаса Эсса, Конрада Шиндлера и Люка Ван Гола *You'll Never Walk Alone: Modeling Social Behavior for Multi-target Tracking*, ICCV 2009. [ETH в OpenTraj](https://github.com/crowdbotp/OpenTraj/blob/master/datasets/ETH/seq_eth/obsmat.txt) · [Hotel в OpenTraj](https://github.com/crowdbotp/OpenTraj/blob/master/datasets/ETH/seq_hotel/obsmat.txt).
- `zara1.txt` — траектории UCY Zara1 из набора к работе Алона Лернера, Йоргоса Хрисанту и Даниэля Лищинского *Crowds by Example*, 2007. Использована текстовая версия из [Social-STGCNN](https://github.com/abduallahmohamed/Social-STGCNN/blob/333d3a57b4d2705e129b21aefefa09c79b2b9ae1/datasets/zara1/test/crowds_zara01.txt).
