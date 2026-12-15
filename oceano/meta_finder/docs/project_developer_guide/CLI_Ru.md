# Внутреннее устройство CLI

## Архитектура модуля

```text
src/meta_finder/
├── __init__.py
├── config.py              ← Настройки конфигурации, аргументы CLI, константы
├── collect.py             ← Основная точка входа приложения, process_all_metadata()
├── discovery.py           ← Поверхностный и рекурсивный поиск файлов данных
├── file_finder.py         ← Обнаружение файлов в структурах директорий
├── metadata_extractor.py  ← Извлечение метаданных из YAML/JSON и GPX файлов
├── data_processor.py      ← Высокоуровневая оркестрация обработки данных
├── data_proc_funcs.py     ← Конкретные функции обработки файлов (извлечение времени)
├── probe.py               ← Поэтапный контракт однократного probe для Scan/UI
├── file_writer.py         ← Генерация выходных файлов (TSV)
├── binary_processor/      ← Извлечение метаданных HDF5/MAT/NC
│   ├── discovery.py         ← Правила расширений/категорий и ранжирование
│   ├── reader.py            ← Основной reader h5py
│   ├── pytables_fallback.py ← Устаревший fallback HDF5/MAT
│   ├── timestamps.py        ← Преобразование меток CF/legacy
│   ├── devices.py           ← ID устройств из групп/столбцов
│   ├── time_ranges.py       ← Временные границы групп/комбинированных таблиц
│   ├── coef.py              ← Кандидаты дат коэффициентов
│   └── metadata.py          ← Оркестрация по приоритету категорий
├── instruments/           ← Реестр инструментов (tcm.py = каноническая спецификация TCM)
├── io_info_files.py       ← Ввод/вывод YAML/JSON info файлов
├── parse_data_file_name.py ← Анализ имён файлов и нормализация идентификаторов устройств
├── parse_cruise_dir_name.py ← Анализ имён директорий экспедиций и построение имён наборов данных
├── create_info_files.py   ← Создание/обновление info_devices@meta_finder.yaml
├── similarity.py          ← Вендорное иерархическое сходство имён папок (без внешних зависимостей)
├── post_processing/       ← Формально интегрированные утилиты (входят в wheel)
│   ├── path_checker.py      ← Проверка доступности путей TSV + mapping переименованных папок
│   ├── path_checker_main.py ← CLI `check-paths` (`python -m meta_finder.post_processing.path_checker_main`)
│   └── check_device_dirs.py ← Отчёт о доступности device-директорий + иерархия symlink (`check-device-dirs`)
├── utils_sys.py           ← Системные утилиты для обработки архивов
└── README.md              ← Указатель пакета на docs/
```

## Точка входа

`collect.py` — основная точка входа, использующая `argparse` для разбора CLI.

### CLI

```bash
# Обработать все директории экспедиций
pixi run collect

# Обработать конкретные каталоги экспедиций/устройств
pixi run collect --input-dirs "B:/Cruises/BalticSea/250415_ABP60"

# Создать/обновить info_devices@meta_finder.yaml файлы
pixi run collect --create-info-files --no-from-data

# Извлечь временные метаданные из файлов данных
pixi run collect --create-info-files

# Интерактивный режим
pixi run collect --interactive
```

### Flow

1. `main()` → `parse_command_line_args()` → `initialize_config()`
2. `collect()` workflow:
   - `file_finder.discover_device_dirs()`
   - `collect.process_all_metadata()`
     - `collect.get_absent_meta()`
       - `file_finder.extract_devices_from_text_output()`
       - `collect.get_all_data_files_for_device_dir()`
       - `collect.add_all_data_paths()`
     - `collect.update_device_metadata_with_time_info()`
       - `collect.get_prioritized_data_sources_for_time_extraction()`
       - `collect.extract_time_metadata_from_prioritized_sources()`
   - `file_writer.write_output_files()`

### Программный API

```python
from meta_finder.collect import main

main(
    top_search_dirs=[Path("B:/Cruises/BalticSea")],
    create_info_files=True,
    from_data=True,
)
```

## Ключевые функции

### Обнаружение файлов

- `file_finder.find_cruise_directories(top_search_dirs)` — Находит каталоги экспедиций в каталогах поиска.
- `file_finder.find_device_dirs(cruise_dir)` — Находит подкаталоги устройств в каталоге экспедиции.
- `file_finder.extract_devices_from_text_output(text_output_dir)` — Извлекает идентификаторы устройств из имён файлов данных или содержимого.
- `file_finder.discover_datafiles_for_all_dev_in_dev_dir(device_dir)` — Обнаруживает файлы данных для всех устройств в директории устройства.

### Извлечение метаданных

- `metadata_extractor.read_metadata_files_to_dict(json_path)` — Извлекает метаданные из файлов метаданных в порядке приоритета: `info_devices@meta_finder.yaml`, `info_devices.yaml`, или `info_devices.json`.
- `data_proc_funcs.read_file_lines_universal(dir_archive, rel_path, max_lines=None, ...)` — Выборка головных/хвостовых строк одного файла или группы файлов, разделённых по времени (голова первого файла + хвост последнего). Сопоставление имён группы идёт по маске датированного префикса (`_build_dated_mask_pattern`, без учёта регистра); при отсутствии датированного префикса используется точное совпадение без учёта регистра, так как файловая система возвращает сохранённое написание (`@i_79.TXT` для запрошенного `@i_79.txt`).
- `data_proc_funcs.extract_time_info_from_text_file(dir_archive, rel_path, averaging_interval)` — Извлекает начальное, конечное время из текстового файла данных. Также извлекает информацию о burst-режиме, когда задан интервал осреднения.
- `data_proc_funcs.extract_time_ranges_from_combined_file(file_path, device_ids)` — Извлекает временные диапазоны для каждого устройства из комбинированного файла данных.
- `binary_processor.extract_time_range_from_binary_table()` — Извлекает временные метаданные из двоичных групп/таблиц.

**Ключевой контракт:** `parse_datetime_from_row` сам определяет формат: сырые столбцы времени инклинометра (Year,Month,Day,H[,M,S]) спасаются **до** fallback на последовательную дату Excel/MATLAB даже без предка `_raw` в пути (произвольные каталоги сканирования) — с проверкой правдоподобия (≥6 полей, целый год 1850–2200, календарно корректная дата), поэтому обычные числовые строки остаются последовательными/мусором. Строка, похожая на полный кортеж Г,М,Д,…, с правдоподобным годом, но некалендарной датой (месяц 13, пустое/битое поле), возвращает `None`, а не уходит в последовательное преобразование. Без этого спасения голый первый столбец (год `2000`) преобразовывался как последовательная дата Excel → `1905-06-22`, и probe ничего не загружал (`test_extract_time_info_unified.py::test_raw_columns_outside_raw_dir`).

Диапазоны времени для проверки краёв и `input.time_ranges` берутся из `csv_io.time_corr.robust_span` (конверт медиана ± k·MAD), поэтому сдвинутые секции и мусорные годы их не раздвигают; большая сдвинутая назад секция файла пишется отдельными скорректированными частями (`csv_io.time_corr.split_sections`).

### Обработка данных

- `data_processor.sort_data_paths(data_paths, device_ids)` — Сортирует пути данных по приоритету для извлечения времени.
- `binary_processor.get_binary_type_and_priority(file_path)` — Определяет категорию TCM и приоритет двоичного файла; `data_processor` делегирует ему.
- `collect.get_absent_meta(meta_in, device_dir, ...)` — Создаёт содержимое для сохранения файлов метаданных.
- `collect.process_all_metadata(cruise_and_its_dev_dirs, ...)` — Основная функция для обработки всех метаданных.

### Запись файлов

- `file_writer.write_files_list(json_metadata, out_path, write_1st_paths)` — Записывает список всех собранных путей в `{yymmdd_HHMM}_files_TCM.tsv`.
- `file_writer.write_metadata_table(metadata_list, meta_tcm_path, write_1st_paths)` — Записывает таблицу метаданных в `{yymmdd_HHMM}_meta_TCM.tsv`.

### Info файлы и пост-обработка

- `io_info_files.read_metadata_file(file_path)` / `write_metadata_file(device_dir, info_file, content)` — Ввод/вывод метаданных YAML/JSON; значения хранятся в раскладке массива метаданных, порядок устройств сохраняется при обновлении.
- `create_info_files.update_devices_meta_file(device_dir, content)` — Сливает обнаруженные устройства в `info_devices@meta_finder.yaml`, сохраняя не-заполнительные значения.
- `similarity.hierarchical_weighed_similarity(s1, s2)` — Вендорное иерархическое сходство имён папок, используемое `post_processing`; без внешних зависимостей.
- `post_processing/` поставляет CLI `check-paths` и `check-device-dirs` — см. [Path Availability Checker](../../src/post_processing/README.md).

### Вспомогательные функции

- `parse_data_file_name.parse_filename_for_metadata(filename)` — Разбирает имя файла для извлечения идентификатора устройства и интервала осреднения.
- `parse_data_file_name.normalize_device_id(device_id)` — Нормализует идентификатор устройства (удаляет подчёркивания, приводит к нижнему регистру и т.д.).
- `parse_cruise_dir_name.add_dataset_name(device_dir, cruise_dir, ...)` — Строит уникальное имя набора данных из имён директорий экспедиции и устройства.
- `utils_sys.read_first_last_lines(archive_path, inner_file, skip_header)` — Читает первые и последние строки файла внутри ZIP или 7z архива.

## Структуры данных

Внутренняя структура данных организует информацию следующим образом:

```python
cruise_path: {
    path of metadata file found: {
        device_name: {
            "data_paths": {(text_output_dir_path, data_file_relative_path): dataname_metadata},
            "gpx": (path to device gpx dir or cruise gpx dir),
            **metadata_from_json
        }
    }
}
```

где:
- `dataname_metadata` — метаданные, извлечённые из имени файла text output данных
- `(text_output_dir_path, data_file_relative_path)` — ключи, отсортированные с описанным приоритетом

## См. также

- [Руководство по началу работы](../user_guide/getting_started_Ru.md)
- [Руководство по обработке](../user_guide/processing_Ru.md)
- [Testing the meta_finder Suites](testing.md)
- [Дерево workflow](workflow_tree_Ru.md)
