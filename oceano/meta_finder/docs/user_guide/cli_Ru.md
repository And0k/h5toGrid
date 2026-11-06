# Руководство по CLI

Задача-ориентированное руководство по интерфейсу командной строки `meta_finder`.
Для справочника по конфигурации см. [Справочник по конфигурации](../reference/config_reference_Ru.md).
Для деталей реализации (архитектура модулей, поток функций) см. [CLI Internals](../project_developer_guide/CLI_Ru.md).

## Базовый вызов

```bash
# Обработать все директории экспедиций
pixi run collect

# Обработать конкретный каталог экспедиции
pixi run collect --input-dirs "B:/Cruises/BalticSea/250415_ABP60"

# Создать/обновить info_devices@meta_finder.yaml файлы
pixi run collect --create-info-files --no-from-data

# Извлечь временные метаданные из файлов данных
pixi run collect --create-info-files
```

## Первый запуск на новых данных

При первой обработке (или без `info_devices@meta_finder.yaml`) программа находит устройства в данных и создаёт YAML с заполнителями. Но **время извлекается лишь для устройств из существующих YAML**, чтобы списки можно было проверить и поправить вручную.

Это означает, что обычно нужно запускать программу **дважды**:

**запуск 1** (с `--create-info-files --no-from-data`):
   - Находит устройства в данных (text_output, _raw, HDF5)
   - Создаёт `info_devices@meta_finder.yaml`
   - Временные поля — заполнители («?»)
   - Предупреждение: «NEW DEVICES FOUND - REQUIRES SECOND RUN»

**запуск 2** (с `--create-info-files`):
   - Читает существующие `info_devices@meta_finder.yaml`
   - Извлекает время для устройств из YAML
   - Записывает диапазоны (time_st, time_en, burst_dt, bursts_t)
   - Остальные метаданные сохраняет

## Переключатели команд

| Переключатель | Описание |
|--------------|----------|
| `--interactive`, `-i` | Опросить каждый параметр по порядку; `*` — дефолты для остальных |
| [`--create-info-files`](../reference/config_reference_Ru.md#create_info_files) | Создать/обновить `info_devices@meta_finder.yaml` |
| [`--no-from-data`](../reference/config_reference_Ru.md#from_data) | Не извлекать метаданные из данных; только существующие info-файлы |
| [`--input-dirs`](../reference/config_reference_Ru.md#input_dirs) | Обрабатываемые каталоги вместо поиска в `--top-search-dirs` |
| `--config` | JSON-файл конфигурации |

## Поведение при повторном запуске

Pipeline обрабатывает идемпотентность автоматически:

| Вывод | Поведение при повторном запуске |
|-------|--------------------------------|
| `info_devices@meta_finder.yaml` | **Обновляется** — только устройства со всеми пустыми значениями получают новую информацию |
| `meta_TCM.tsv` | **Перезаписывается** — регенерируется из текущего состояния |
| `files_TCM.tsv` | **Перезаписывается** — регенерируется из текущего состояния |

При [`overwrite_bad_devs_in_info_files=True`](../reference/config_reference_Ru.md#overwrite_bad_devs_in_info_files) (по умолчанию) новую информацию получают лишь устройства со всеми пустыми значениями («?», «-» или «»); остальные значения сохраняются.

## См. также

- [Руководство по началу работы](getting_started_Ru.md)
- [Руководство по конфигурации](configuration_Ru.md) — руководство по конфигурации
- [Руководство по вводу/выводу](input_output_Ru.md) — форматы данных
- [Руководство по обработке](processing_Ru.md) — внутренности workflow
- [Справочник по конфигурации](../reference/config_reference_Ru.md) — точная спецификация полей конфигурации
- [Спецификация форматов ввода/вывода](../reference/io_formats_Ru.md) — контракты форматов
