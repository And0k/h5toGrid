# Справочник по конфигурации

Авторитетная спецификация всех полей конфигурации. Определено в [`config.py`](../../src/meta_finder/config.py) (датакласс `Config`).

## `top_search_dirs`

Каталоги поиска данных экспедиций.

- **Тип:** `tuple[Path, ...]`
- **По умолчанию:** жёстко заданные пути (обычно не подходят — укажите явно или используйте `--input-dirs`)
- **CLI:** `--top-search-dirs`

## `input_dirs`

Обрабатываемые каталоги экспедиций/устройств, переопределяющие `top_search_dirs`.

- **Тип:** `Optional[List[Path]]`
- **По умолчанию:** `None`
- **CLI:** `--input-dirs`

Если заданы, поиск в `top_search_dirs` не выполняется.

## `create_info_files`

Создавать или обновлять файлы `info_devices@meta_finder.yaml`.

- **Тип:** `bool`
- **По умолчанию:** `False`
- **CLI:** `--create-info-files` / `--no-create-info-files`

При True сканирует каталоги экспедиций, находит устройства в text_output, _raw или бинарных файлах и создаёт/обновляет `info_devices@meta_finder.yaml` со значениями «?» для отсутствующих метаданных.

## `from_data`

Извлекать метаданные из файлов данных.

- **Тип:** `bool`
- **По умолчанию:** `True`
- **CLI:** `--from-data` / `--no-from-data`

True: извлекает метаданные (временные диапазоны, устройства и т.д.) и объединяет с info-метаданными. False: только существующие info-файлы, без извлечения из данных.

## `extract_hdf5_times`

Временные метаданные из бинарных файлов по приоритету категорий.

- **Тип:** `bool`
- **По умолчанию:** `True`
- **CLI:** `--extract-hdf5-times`

Историческое имя охватывает HDF5, MAT и NC. Без text_output — порядок категорий; в категории NC важнее H5/MAT.

Требуется опциональный `h5py`. `pytables` — лишь fallback для старых раскладок HDF5/MAT; NC его не использует. Без бэкендов настройка игнорируется, бинарное обнаружение пропускается.

## `extract_hdf5_coef_dates`

Даты коэффициентов из бинарных файлов.

- **Тип:** `bool`
- **По умолчанию:** `False`
- **CLI:** `--extract-hdf5-coef-dates`

Историческое имя охватывает HDF5, MAT и NC.

## `max_burst_time_detection`

Максимальное время анализа burst-режима, с.

- **Тип:** `int`
- **По умолчанию:** `10800` (3 часа)
- **CLI:** `--max-burst-time-detection`

Код оценивает интервал по строкам 1 и 20, затем считает число строк на этот промежуток.

## `default_text_file_averaging`

Осреднение по умолчанию для текстовых файлов без осреднения.

- **Тип:** `float`
- **По умолчанию:** `2.0001`
- **CLI:** `--default-text-file-averaging`

Такие файлы получают это значение и сортируются штатно; 2.0001 чуть ниже приоритета файлов 2с.

## `ptn_dir_exclude`

Regex-шаблоны пропускаемых каталогов и HDF5-файлов.

- **Тип:** `list[str]`
- **По умолчанию:** `[r".*-(?:\.|$)", "^bad$", "^test[^.]*$"]`
- **CLI:** `--ptn-dir-exclude`

Совпавшие записи пропускаются.

## `device_dir_pattern`

Производный составной regex стандартных каталогов устройств; строится в `Config.__post_init__` из `ptn_device_dir_keywords` и `ptn_device_dir_sep`.

- **Тип:** `str`
- **По умолчанию:** скомпилирован из `ptn_device_dir_keywords` и `ptn_device_dir_sep`
- **CLI:** нет; настраивайте `--ptn-device-dir-keywords` и `--ptn-device-dir-sep`

Ключевые слова устройств (`inclinometer`, `incl`, `tcm`, `wavegauge`, `wave_gauge`, `pres`, `@i[0-9]`) или типы (`i`, `w`, `incl`, `wg`) после разделителей (`_`, `@`, `#`, цифры, `-`). Типам нужны запятая, точка с запятой или конец строки.

## `ptn_device_dir_keywords`

Находит каталоги устройств и отбирает GPX с такими ключевыми словами.

- **Тип:** `str`
- **По умолчанию:** `r"inclinometers?|incl|tcm|wave_?gau?ges?|pressure|pres|@i[0-9]?"`
- **CLI:** `--ptn-device-dir-keywords`

## `ptn_device_dir_sep`

Разделители перед именами устройств в каталогах устройств.

- **Тип:** `str`
- **По умолчанию:** `r"(?:[_+-]?[@#]|^_)"`
- **CLI:** `--ptn-device-dir-sep`

Находит и каталоги, начинающиеся с имени устройства без разделителя.

## `ptn_device_type`

Только тип устройства, без модели и номера.

- **Тип:** `str`
- **По умолчанию:** `data_layout.device_ids.device_type_pattern`
- **CLI:** `--ptn-device-type`

Шаблоны вроде `i`, `w`, `incl`, `wg`. Строительный блок других шаблонов.

## `ptn_device_model`

Необязательный суффикс модели устройства.

- **Тип:** `str`
- **По умолчанию:** `data_layout.device_ids.device_model_pattern`
- **CLI:** `--ptn-device-model`

`b` (bottom), `p` (pressure) или пустая строка. Строительный блок других шаблонов.

## `ptn_device_num`

Номер устройства.

- **Тип:** `str`
- **По умолчанию:** `data_layout.device_ids.device_num_pattern`
- **CLI:** `--ptn-device-num`

Одна или более цифр. Строительный блок других шаблонов.

## `ptn_devices_groups_part`

Гибкий regex идентификаторов устройств в именах text_output.

- **Тип:** `str`
- **По умолчанию:** строится в `Config.__post_init__` из блоков type/model/number
- **CLI:** `--ptn-devices-groups-part`

Одиночные устройства, списки, диапазоны и сложные шаблоны (например, `i3,5,9,w1-6`).

## `ptn_search_gpx`

Фильтр навигационных GPX-файлов.

- **Тип:** `str`
- **По умолчанию:** `""` (подставляется `ptn_device_id`)
- **CLI:** `--ptn-search-gpx`

Пустое значение включает все GPX; заданное — только совпавшие.

## `output_format`

Выходные форматы.

- **Тип:** `List[str]`
- **По умолчанию:** `["tsv"]`
- **CLI:** `--output-format`

## `output_dir`

Каталог выходных файлов.

- **Тип:** `Optional[Path]`
- **По умолчанию:** `None` (каталог `meta` относительно текущей рабочей директории)
- **CLI:** `--output-dir`

## `overwrite_bad_devs_in_info_files`

Выборочное обновление записей устройств в info-файлах.

- **Тип:** `bool`
- **По умолчанию:** `True`
- **CLI:** `--overwrite-bad-devs-in-info-files`

Новую информацию получают только устройства со всеми пустыми значениями («?», «-» или «»); существующие значения и порядок сохраняются.

## `raw_hdf5_cols`

Столбцы, запускающие извлечение info из сырых бинарных файлов.

- **Тип:** `set`
- **По умолчанию:** `{"coef_date", "raw_date_range"}`
- **CLI:** `--raw-hdf5-cols`

Опции: «coef_date», «raw_date_range». Историческое имя охватывает HDF5, MAT и NC в `_raw/`.

## `extensions_text`

Расширения текстовых файлов данных.

- **Тип:** `set`
- **По умолчанию:** `set(data_layout.constants.text_exts)`
- **CLI:** `--extensions-text`

## `extensions_archive`

Подсказки расширений архивов. Любой другой файл, не являющийся известным типом данных, проверяется по содержимому доступными бэкендами (libarchive, py7zr), поэтому 7z/rar/tar/… работают без перечисления здесь.

- **Тип:** `set`
- **По умолчанию:** `set(data_layout.constants.archive_exts)`
- **CLI:** `--extensions-archive`

## `extensions_hdf5`

Расширения HDF5/MAT.

- **Тип:** `set`
- **По умолчанию:** `set(data_layout.constants.hdf5_exts)`
- **CLI:** `--extensions-hdf5`

## `extensions_nc`

Расширения NC.

- **Тип:** `set`
- **По умолчанию:** `set(data_layout.constants.nc_exts)`
- **CLI:** `--extensions-nc`

## `extensions_binary`

Вычисляемое объединение `extensions_hdf5` и `extensions_nc`.

- **Тип:** `set`
- **По умолчанию:** `extensions_hdf5 | extensions_nc`
- **CLI:** нет

Канонические значения — в разделе
[Binary extensions and TCM DB suffixes](../../../../shared/data_layout/docs/layout.md#binary-extensions-and-tcm-db-suffixes).

## `logging_level`

Уровень логирования.

- **Тип:** `Union[str, int]`
- **По умолчанию:** `INFO` (20)
- **CLI:** `--logging-level`

Строка (DEBUG, INFO, WARNING, ERROR, CRITICAL) или число.

## `cache_files_number`

Кэш чтения файлов против избыточных обращений.

- **Тип:** `int`
- **По умолчанию:** `2000`
- **CLI:** `--cache-files-number`

## `temp_dir`

Временный каталог.

- **Тип:** `Optional[Path]`
- **По умолчанию:** `None` (`src/meta_finder/temp`)
- **CLI:** `--temp-dir`

## Поля файлов метаданных

Поля и индексы массива — [`io_info_files.py`](../../src/meta_finder/io_info_files.py) (`info_devices_field_names_extended`). Полная таблица — [Порядок элементов массива](io_formats_Ru.md#порядок-элементов-массива).

## См. также

- [Руководство по конфигурации](../user_guide/configuration_Ru.md)
- [Спецификация форматов ввода/вывода](io_formats_Ru.md)
