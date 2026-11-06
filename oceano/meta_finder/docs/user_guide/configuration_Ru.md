# Руководство по конфигурации

Конфигурация — датакласс с CLI-аргументами. Точная спецификация — в [Справочнике по конфигурации](../reference/config_reference_Ru.md), реализация — в [Внутреннем устройстве CLI](../project_developer_guide/CLI_Ru.md).

## Основные параметры

- [`top_search_dirs`](../reference/config_reference_Ru.md#top_search_dirs): каталоги поиска данных экспедиций (значение по умолчанию жёстко задано — укажите явно или переопределите `--input-dirs`)
- [`input_dirs`](../reference/config_reference_Ru.md#input_dirs): обрабатываемые каталоги, переопределяющие `top_search_dirs` (по умолчанию: None); удобно для отладки отдельных экспедиций
- [`create_info_files`](../reference/config_reference_Ru.md#create_info_files): создавать/обновлять `info_devices@meta_finder.yaml` (по умолчанию: False)
- [`from_data`](../reference/config_reference_Ru.md#from_data): извлекать метаданные из данных и объединять с info-метаданными; при False — только существующие info-файлы (по умолчанию: True)
- [`extract_hdf5_times`](../reference/config_reference_Ru.md#extract_hdf5_times): временные метаданные из бинарных файлов по приоритету категорий (если нет text_output). Историческое имя охватывает HDF5, MAT и NC (по умолчанию: True)
- [`extract_hdf5_coef_dates`](../reference/config_reference_Ru.md#extract_hdf5_coef_dates): даты коэффициентов из бинарных файлов (по умолчанию: False)
- Бинарным метаданным нужен опциональный `h5py`. `pytables` — лишь fallback для старых раскладок HDF5/MAT; NC его не использует. Без бэкендов бинарное обнаружение пропускается.
- [`max_burst_time_detection`](../reference/config_reference_Ru.md#max_burst_time_detection): максимум анализа burst-режима (по умолчанию: 10800 = 3 часа). Интервал оценивается по строкам 1 и 20, затем считается число строк на этот промежуток.
- [`default_text_file_averaging`](../reference/config_reference_Ru.md#default_text_file_averaging): осреднение файлов без осреднения в имени (по умолчанию: 2.0001 с — чуть ниже приоритета файлов 2с)

## Шаблоны и обнаружение

- [`ptn_dir_exclude`](../reference/config_reference_Ru.md#ptn_dir_exclude): пропускаемые каталоги и HDF5-файлы (по умолчанию: `[".*-(?:\\.|$)", "^bad$", "^test[^.]*$"]`)
- [`device_dir_pattern`](../reference/config_reference_Ru.md#device_dir_pattern): составной regex каталогов устройств из `ptn_device_dir_keywords` и `ptn_device_dir_sep`
- Блоки шаблонов и фильтр GPX: [`ptn_device_dir_keywords`](../reference/config_reference_Ru.md#ptn_device_dir_keywords), [`ptn_device_dir_sep`](../reference/config_reference_Ru.md#ptn_device_dir_sep), [`ptn_device_type`](../reference/config_reference_Ru.md#ptn_device_type), [`ptn_device_model`](../reference/config_reference_Ru.md#ptn_device_model), [`ptn_device_num`](../reference/config_reference_Ru.md#ptn_device_num), [`ptn_devices_groups_part`](../reference/config_reference_Ru.md#ptn_devices_groups_part), [`ptn_search_gpx`](../reference/config_reference_Ru.md#ptn_search_gpx)

## Остальные параметры

- [`output_dir`](../reference/config_reference_Ru.md#output_dir): каталог выходных файлов (по умолчанию: None — каталог `meta` относительно текущей рабочей директории)
- [`raw_hdf5_cols`](../reference/config_reference_Ru.md#raw_hdf5_cols): столбцы, запускающие извлечение info из `_raw/*.h5`, `_raw/*.hdf5`, `_raw/*.mat` и `_raw/*.nc`. Историческое имя охватывает бинарные источники; опции — «coef_date» и «raw_date_range» (по умолчанию: `{"coef_date", "raw_date_range"}`)
- [`logging_level`](../reference/config_reference_Ru.md#logging_level): уровень логирования — строка (DEBUG, INFO, WARNING, ERROR, CRITICAL) или число (по умолчанию: INFO, то есть 20)
- [`output_format`](../reference/config_reference_Ru.md#output_format): выходные форматы (по умолчанию: `["tsv"]`)
- [`overwrite_bad_devs_in_info_files`](../reference/config_reference_Ru.md#overwrite_bad_devs_in_info_files): обновляет лишь устройства со всеми пустыми значениями («?», «-» или «»), сохраняя существующие значения и порядок в `info_devices@meta_finder.yaml` (по умолчанию: True)
- [`cache_files_number`](../reference/config_reference_Ru.md#cache_files_number): кэш чтения файлов против избыточных обращений (по умолчанию: 2000)
- [`temp_dir`](../reference/config_reference_Ru.md#temp_dir): временный каталог (по умолчанию: None — `src/meta_finder/temp`)
- Расширения: [`extensions_text`](../reference/config_reference_Ru.md#extensions_text), [`extensions_archive`](../reference/config_reference_Ru.md#extensions_archive), [`extensions_hdf5`](../reference/config_reference_Ru.md#extensions_hdf5), [`extensions_nc`](../reference/config_reference_Ru.md#extensions_nc), [`extensions_binary`](../reference/config_reference_Ru.md#extensions_binary)

Все параметры задаются аргументами командной строки; JSON-файл подключается опцией `--config`.

## Два запуска

При первой обработке (или без `info_devices@meta_finder.yaml`) программа находит устройства и создаёт YAML с заполнителями. Но **временные данные извлекаются лишь для устройств из существующих YAML**, чтобы списки можно было проверить и поправить вручную.

Обычно нужны **два запуска**:

1. **Первый** (с `--create-info-files --no-from-data`):
   - Находит устройства в данных (text_output, _raw, HDF5)
   - Создаёт `info_devices@meta_finder.yaml`
   - Временные поля — заполнители («?»)

2. **Второй** (с `--create-info-files`):
   - Читает существующие `info_devices@meta_finder.yaml`
   - Извлекает время для устройств из YAML
   - Записывает диапазоны (time_st, time_en, burst_dt, bursts_t)
   - Остальные метаданные сохраняет

## См. также

- [Руководство по CLI](cli_Ru.md)
- [Руководство по вводу/выводу](input_output_Ru.md)
- [Руководство по обработке](processing_Ru.md)
- [Справочник по конфигурации](../reference/config_reference_Ru.md) — точная спецификация полей
