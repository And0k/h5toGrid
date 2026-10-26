import re
import shutil
from datetime import datetime
from pathlib import Path

from data_layout import constants as dlc
from data_layout import dates as dld

from . import log_class

lf = log_class.styled_logger(__name__)

# Соответствие названий приборов названию папок
alt_name_to_lpo_name = {
    "Castaway": "Castaway",
    "SST_48Mc#1253": "SST48",
    "SST_90M#81": "SST90",
    "SAIV_SD208#1735": "SAIV",
    "Idronaut_OS316#494": "Idronaut316_494",
    "Idronaut_OS316#493": "Idronaut316_493",
    "Idronaut_OS310": "Idronaut310",
    "MWS12#3613": "MWS12"
}


# Паттерн для директории зонда: ProbeType_Probe
probe_pattern = re.compile(r"^(?P<ProbeType>[A-Za-z]+)_(?P<Probe>.+)$")


def find_and_copy_cruise_files(
        cruise_input_dir: Path = None, cruises_input_dir: Path = None,
        copy_to_standard_subdir: Path = None):
    """
    Ищет файлы в директориях со структурой {YYMMDD}_{CruiseName}/{ProbeType}_{Probe}/_raw
    и при необходимости копирует их в стандартизированную структуру.

    Args:
        cruises_input_dir (Path): Путь к директории с данными круизов начинающихся с yymmdd
        cruise_input_dir: Альтернативно: путь к 1 директории начинающейся с yymmdd
        copy_to_standard_subdir (Path, optional): Путь для копирования в стандартизированную структуру

    Returns:
        list: Список словарей с полями: date, YYMMDD, Cruise, ProbeType, Probe
    """
    metas = []
    processed_entries = set()  # Чтобы не дублировать записи

    # Проходим по всем поддиректориям первого уровня
    for cruise_dir in (
        cruises_input_dir.glob(dlc.dated_dir_glob) if cruises_input_dir else [cruise_input_dir]
        ):
        if not cruise_dir.is_dir():
            continue

        # Проверяем соответствие паттерну круиза через общий парсер дат
        dated_match = dld.dated_dir_re.match(cruise_dir.name)
        if dated_match is None:
            continue
        groups = dated_match.groupdict()
        rest = (groups.get("rest") or "").lstrip("_-")
        if not rest:
            continue
        cruise_name = rest

        # Преобразуем дату в datetime
        try:
            if groups.get("iso_year") is not None:
                full_year = int(groups["iso_year"])
                month = int(groups["iso_month"])
                day = int(groups["iso_day"]) if groups.get("iso_day") else 1
            else:
                yymmdd = (
                    (groups.get("YY") or "")
                    + (groups.get("MM") or "")
                    + (groups.get("DD") or "")
                )
                if len(yymmdd) < 4:
                    continue
                year = int(yymmdd[:2])
                month = int(yymmdd[2:4])
                day = int(yymmdd[4:6]) if len(yymmdd) >= 6 else 1
                full_year = 2000 + year if year < 30 else 1900 + year
            date_obj = datetime(full_year, month, day)
        except (ValueError, IndexError):
            # Пропускаем, если дата некорректна
            continue

        # Ищем директории зондов
        for probe_dir in cruise_dir.iterdir():
            if not probe_dir.is_dir():
                continue

            probe_match = probe_pattern.match(probe_dir.name)
            if not probe_match:
                continue

            probe_type = probe_match.group("ProbeType")
            probe = probe_match.group("Probe")
            try:
                probe = alt_name_to_lpo_name[probe]
            except KeyError:
                lf.warning(
                    f"Probe name {probe} in folder already matches LPO standard: keeping as is"
                    if probe in alt_name_to_lpo_name.values() else
                    f"Don't know how to convert probe name {probe} to LPO standard: keeping as is"
                )


            # Ищем директорию _raw
            raw_dir = probe_dir / dlc.raw_dir
            if not raw_dir.is_dir():
                continue

            # Создаем уникальный ключ для комбинации
            entry_key = (yymmdd, cruise_name, probe_type, probe)
            if entry_key in processed_entries:
                continue

            processed_entries.add(entry_key)

            # Собираем информацию
            meta_probe = {
                "date": date_obj.date(),
                "Cruise": f"{cruise_name}_{date_obj.strftime('%Y.%m.%d')}",
                "ProbeType": probe_type,
                "Probe": probe,
            }

            # Копируем файлы, если указан путь для копирования
            if copy_to_standard_subdir:

                # Создаем путь назначения для исходных данных
                dest_probe_dir = copy_to_standard_subdir / meta_probe["Cruise"] / probe_type / probe
                dest_raw_dir = dest_probe_dir / dlc.ctd_exported_dir

                # Если уже существует не пустая директория {Probe} (или файл - что будет странно) то
                # НЕ КОПИРУЕМ
                if dest_probe_dir.exists():
                    _ = dest_probe_dir.is_dir()
                    empty_dir = not (_ and any(dest_probe_dir.iterdir()))
                    if not empty_dir or _:
                        lf.warning(
                            f"Destination ({'not empty probe folder' if _ else 'FILE'}) "
                            f"{dest_probe_dir} already exists: skipping to copy data, continue"
                        )
                        metas.append(meta_probe)
                        continue

                # Создаем директории, если они не существуют
                dest_raw_dir.mkdir(parents=True, exist_ok=True)

                # Копируем все файлы из _raw
                for file_path in raw_dir.rglob("*"):
                    if file_path.is_file():
                        dest_path = dest_raw_dir / file_path.relative_to(raw_dir)
                        dest_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(file_path, dest_path)

                lf.info(f"{cruise_dir.name}/{probe_dir} raw files copied to {dest_raw_dir}")

            metas.append(meta_probe)
    return metas
