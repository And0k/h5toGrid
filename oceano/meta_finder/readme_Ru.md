[←English](readme.md)

# Meta Finder

Сбор метаданных из файлов в директориях экспедиций для инклинометров (TCM), волнографов и комбинированных устройств АО ИО РАН.

## С чего начать

Из корня репозитория:

```powershell
pixi run collect
pixi run check-paths
pixi run check-device-dirs
```

`collect` сканирует директории экспедиций и записывает таблицы метаданных;
проверки валидируют пути и структуру директорий устройств. Полные опции:
[Руководство по CLI](docs/user_guide/cli_Ru.md) и
[Руководство по конфигурации](docs/user_guide/configuration_Ru.md).

## Документация

### [Руководства пользователя](docs/user_guide/)

- [Руководство по началу работы](docs/user_guide/getting_started_Ru.md)
- [Руководство по CLI](docs/user_guide/cli_Ru.md)
- [Руководство по конфигурации](docs/user_guide/configuration_Ru.md)
- [Руководство по вводу/выводу](docs/user_guide/input_output_Ru.md)
- [Руководство по обработке](docs/user_guide/processing_Ru.md)
- [Path Availability Checker](src/meta_finder/post_processing/README.md)
- [Сообщения консоли](docs/user_guide/console_messages_Ru.md)
- [Описание таблицы метаданных](docs/user_guide/metadata_table_Ru.md)

### [Справочник](docs/reference/)

Точные авторитетные спецификации.

- [Спецификация форматов ввода/вывода](docs/reference/io_formats_Ru.md)
- [Справочник по конфигурации](docs/reference/config_reference_Ru.md)

### [Руководство Python разработчика](docs/python_developer_guide/)

- [Examples](docs/python_developer_guide/examples.md)

### [Руководство разработчика проекта](docs/project_developer_guide/)

Внутренняя архитектура и инструкции по сборке.

- [Внутреннее устройство CLI](docs/project_developer_guide/CLI_Ru.md)
- [Discovery and instrument registry](docs/project_developer_guide/discovery_and_instruments.md)
- [Testing the meta_finder Suites](docs/project_developer_guide/testing.md)
- [Правила оформления документации](docs/project_developer_guide/doc_authoring_Ru.md)
- [Двоичная функциональность (HDF5/MAT/NC)](docs/project_developer_guide/binary_functionality_Ru.md)
- [Обработка множественных интервалов](docs/project_developer_guide/multiple_intervals_Ru.md)
- [Дерево workflow](docs/project_developer_guide/workflow_tree_Ru.md)

## Интеграция

`meta_finder` — слой обнаружения и метаданных для
[tcm](../tcm/). `tcm` переиспользует обнаружение устройств, ввод-вывод
метаданных и перечисление файлов. Подробности:
[meta_finder Integration](../tcm/docs/reference/meta_finder_integration.md).

