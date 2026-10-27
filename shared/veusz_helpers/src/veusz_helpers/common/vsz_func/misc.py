"""Generic helpers: unit dict I, ru/en translation, registry language, safe-call wrappers.

Note: Annotations not used as not supported in Veusz 3.2 (see package docstring).
"""

import builtins
import winreg
from collections.abc import Callable
from logging import exception, warning
from typing import Any

import numpy as np

try:  # use Veusz language settings for this module text output functions
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "SOFTWARE\\veusz.org\\veusz") as _:
        lang = "ru" if winreg.QueryValueEx(_, "ui_english")[0] == "False" else "en"
except FileNotFoundError:  # Veusz may not be installed, so no key exists
    lang = "en"

def f_safe(fun_get_var: Callable[[str], Any], *args, err_out=None, debug=False, **kwargs):
    try:
        return fun_get_var(*args, **kwargs)
    except Exception:
        if debug:
            try:
                arg_in = ", ".join(args)
            except Exception:
                arg_in = ""
            exception(arg_in)
        return err_out


def fself(fun, a, *args):
    """Useful when need multi line function that is not exist here and you don't want create one here"""
    fun(a, *args)
    return a


def sl(x) -> slice:
    """
    Slice
    :param x:
    - if number of x elements > 3 takes 1st and last only. Todo: course the indexing to iterate through pairs: possible?
    - ravel x if elements < 2 dimensions
    """
    try:
        x = np.ravel(x)
    except ValueError:
        pass  # setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions.
    args = [None if np.isnan(i) else int(i) for i in x]
    try:
        return slice(*args)
    except TypeError:
        return slice(args[0], args[-1])


def try_(fun, *args, **kwargs):
    try:
        return fun(*args, **kwargs)
    except Exception as e:
        warning(e)


def c1(s):
    """Capitalize 1st letter only"""
    return f"{s[0].upper()}{s[1:]}"


en2ru = {
    "#": "№",
    "CTD": "СТД",
    "Day": "День",
    "E": "в.д.",
    "Hz": "Гц",
    "N": "с.ш.",
    "Oxygen concentration": "Концентрация кислорода",
    "TCM": "инклинометр",
    "TCM ": "ИИТ",  # alternative variant
    "Time": "Время",
    "V": "В",
    "a.": "а.",
    "b.": "б.",
    "c.": "в.",
    "above": "выше",
    "above bottom": "от дна",
    "accelerometer": "акселерометр",
    "accuracy": "погрешность",
    "across all": "по всем",
    "after": "после",
    "all": "все",
    "along": "вдоль",
    "and": "и",
    "anchor": "якорь",
    "axis": "ось",
    "azimuth": "азимут",
    "as per": "согласно",
    "at bot.": "у дна",  # not works, so any points are
    "at bottom": "у дна",
    "at": "на",
    "atmospheric": "атмосферное",
    "avg. bin": "ячейка уср.",  # not works with points
    "averaging bin": "ячейка усреднения",
    "avg": "уср",
    "band": "полоса",
    "band-pass": "полосовой",
    "between": "между",
    "bin": "ячейка",
    "blow to": "куда дует",
    "blow from": "откуда дует",
    "bot": "нижн",
    "bottom": "дно",
    "buoy": "буй",
    "by": "по",
    "by data": "по данным",
    "by reanalysis": "по реанализу",
    "by inclinometer": "по инклинометру",
    "by inclinometers": "по инклинометрам",
    "by temperature sensor": "по датчику температуры",
    "by temperature sensor chain": "по термокосе",
    "by tilt current meter": "по инклинометру",
    "by tilt current meters": "по инклинометрам",
    "by weather station": "с метеостанции",
    "calibration": "градуировка",
    "central": "центральный",
    "chain": "цепь",
    "cm": "см",
    "component": "составляющая",
    "concentration": "концентрация",
    "conductivity": "электропроводность",
    "correspondingly": "соответственно",
    "corrected": "исправленный",
    "counts": "отсчеты",
    "current": "течение",
    "current rose": "роза течений",
    "current velocity": "скорость течения",
    "current velocity vector time series": "временной ряд векторов скорости течения",
    "current direction": "направление течения",
    "dBar": "дБар",
    "data": "данные",
    "data max": "макс. значение",
    "depth": "глубина",
    "device": "прибор",
    "dev": "пр",
    "dew point": "точка росы",
    "direction": "направление",
    "displacement": "смещение",
    "dissolved": "растворенный",
    "downcast": "опускания",
    "each": "каждого",
    "every": "каждые",
    "error": "ошибка",
    "for": "для",
    "from": "с",
    "from ship weather station": "с судовой метеостанции",
    "g": "г",
    "h": "ч",
    "heaving": "волнение",
    "humidity": "влажность",
    "in": "в",
    "inclination": "наклон",
    "inclinometer": "инклинометрический измеритель",
    "including": "включая",
    "index": "№",
    "interpolation": "интерполяция",
    "interval": "интервал",
    "irrelevant": "ненужный",
    "isoline": "изолиния",
    "isolines": "изолинии",
    "isotherm": "изотерма",
    "its": "его",
    "fit": "аппроксимация",
    "fitted": "аппроксимированный",
    "flow to": "куда течет",
    "filter": "фильтр",
    "filtering": "фильтрация",
    "frequency": "частота",
    "junked": "отфильтровано",
    "kg": "кг",
    "km": "км",
    "l": "л",
    "latitude": "широта",
    "Legend": "Условные обозначения",
    "longitude": "долгота",
    "lowest": "нижн.",
    "m": "м",
    "magnitude": "модуль",
    "magnitude1": "абсолютное значение",
    "magnetometer": "магнитометр",
    "manufacture": "производитель",
    "mean": "среднее",
    "measured": "измеренный",
    "measuredж": "измеренная",
    "measured by inclinometerж": "измеренная инклинометром",
    "measured by inclinometersж": "измеренная инклинометрами",
    "measured by tilt current meterж": "измеренная инклинометром",
    "measured by tilt current metersж": "измеренная инклинометрами",
    "measurement": "измерение",
    "mm": "мм",
    "mmol": "ммоль",
    "model": "модель",
    "month": "месяц",
    "more": "более",
    "moving average": "скользящее среднее",
    "mS": "мСм",
    "mV": "мВ",
    "mg": "мг",
    "name": "название",
    "narrowband": "узкополосный",
    "no": "не",
    "no ": "без ",
    "not": "не",
    "normalized": "нормированные",
    "north": "северный",
    "notation": "обозначение",
    "of": "",
    "of current": "течения",
    "of current velocity": "скорости течения",
    "of isoline": "изолинии",
    "of microprocessor": "микропроцессора",
    "of temperature": "температуры",
    "of temperature sensor": "датчика температуры",
    "of band pass filter": "полосового фильтра",
    "of buoy": "буя",
    "on": "на",
    "on point": "на точку",
    "orig": "исх",
    "original": "исходно",
    "over": "за",
    "oxygen": "кислород",
    "packet": "пакет",
    "packet start": "начало пакета",
    "parameter": "параметр",
    "past": "от",
    "perpendicular ": "перпендикулярно ",
    "point": "точка",
    "polynom": "полином",
    "pos": "полож",
    "power spectrum density": "спектральная плотность мощности",
    "probe": "датчик",
    "progressive vector diagram": "годограф",
    "pressure": "давление",
    "pressure force": "сила давления",
    "psu": "епс",
    "reanalysis": "реанализ",
    "relative to": "относительно",
    "residual error": "остаточная погрешность",
    "residual errors": "остаточные погрешности",
    "resulting": "полученный",
    "Root": "Корень",
    "raw": "исходные",
    "run": "пуск",
    "s": "c",
    "salinity": "соленость",
    "sampling": "съем данных",
    "sat": "нас",
    "seaward": "со стороны моря",
    "sea depth": "глубина",
    "sedimentary trap": "седиментационная ловушка",
    "selected": "выбранный",
    "sensor": "датчик",
    "Mean Square Error": "среднеквадратичная ошибка",
    "smoothed": "сглажено",
    "std": "CKO",
    "shift": "сдвиг",
    "ship weather station": "судовая метеостанция",
    "shore": "берег",
    "shoreward": "со стороны берега",
    "source": "исходный",
    "speed": "скорость",
    "spec": "из спецификации",
    "st": "ст",
    "temperature": "температура",
    "temperature sensor": "датчик температуры",
    "temperature sensor chain": "термокоса",
    "then": "затем",
    "tracker": "трекер",
    "tilt current meter": "инклинометрический измеритель",
    "time": "время",
    "time resolution": "временное разрешение",
    "their": "их",
    "to the shore": "берегу",
    "top": "верх",
    "total precipitation": "сумма осадков",
    "units": "ед.",
    "upcast": "поднятия",
    "useful": "нужный",
    "used": "использовался",
    "used-": "исп.",
    "velocity": "скорость",
    "velocity magnitude": "модуль скорости",
    "vectors": "вектора",
    "vector components": "составляющие вектора",
    "vector projections": "проекции вектора",
    "zeroing": "калибровка нуля",
    "wave gauge": "волнограф",
    "wave": "волнение",
    "weather station": "метеостанция",
    "wider": "шире",
    "wind": "ветер",
    "wind rose": "роза ветров",
    "wind speed": "скорость ветра",
    "with": "с",
}


class DictKeyIfNoVal(dict):
    """
    Class that returns:
    - key if key not in dict with exceptions below,
    - if key[0] is:
        - in range of Cyrillic characters: if En return '' else return key as is
        - equal '_': if En return other chars else split key, translate each word and return combined result words in reverse order. Before translation all "_" in all words are replaced with " " so it "_" can be used to group words with space before translation.
        - is upper, then translates lower word and if success returns translation with 1st capitalized char
    - if key ends with '_' and translation is on (i.e. class is not empty) then returns ''
    else key with last '_' is replaced with ' '. Thus, putting English word with '_' suffix without space to next word allows to remove translating word with space.
    - if key ends with Russian, except 'ж', then removes Russian suffix, and spaces counting spaces Nsp. Output will be translated word except Nsp last letters + Russian suffix.
    - if key ends with digit or 'ж' and class is not empty then tries to return corresponding value from class as usual
    else key without last letter. Letter is used to add additional translation (feminin if ж).

    from translation.
    """

    def __getitem__(self, key):
        b_translate = builtins.bool(self)
        if b_translate:
            out = self.get(key)
            if out is not None:
                # Simple translation was successful
                return out

        # Check 1st character
        char0 = key[0]
        if 0x0400 <= ord(char0) <= 0x04FF:
            # if in range of Cyrillic characters then keep key as is if Ru else delete
            return key if b_translate else ""
        elif char0 == "_":
            return (
                " ".join(self.__getitem__(k) for k in reversed(key[1:].split())) if b_translate else key[1:]
            )
        elif char0.isupper():
            out = self.get(key)
            if out:
                return c1(out)

        # Check/replace last characters
        i = -1
        char = key[i]
        if char == "_":  # replace in `self` last '_' with ' '
            return "" if b_translate else key[:i] + " "
        elif char.isdigit() or char == "ж":
            return key if b_translate else key[:-1]
        elif 0x0400 <= ord(char) <= 0x04FF:
            # if in range of Cyrillic characters then replace last characters with them if Ru
            # if char in ('а', 'е', 'и', 'х', 'я'):
            i_prev = i - 1
            while 0x0400 <= ord(key[i_prev]) <= 0x04FF:
                i_prev -= 1
                i -= 1
            chars_add = key[i:]

            # remove spaces increasing number of returned characters
            i_remove = i
            # print(key[i_prev], key[:i], i)
            while key[i_prev] == " ":
                i_prev -= 1
                i -= 1
                i_remove += 1

            # English word cleaned
            key = key[:i]  # en_word
            if not b_translate:
                return key

            # Translation
            out = self.get(key)
            if out is not None:
                # Simple translation is successful
                return f"{out[: i_remove or None]}{chars_add}"

            if key[-1] == "s":
                out = self.get(key[:-1])
                return f"{pl(out)[: i_remove or None]}{chars_add}"
        elif char == "s":  # translate without last "s" then make plural
            out = self.get(key[:-1])
            if out:
                return plru(out)
        return key


I = DictKeyIfNoVal(en2ru if lang == "ru" else {})


def plru(text):
    """Make russian word `text` to plural"""
    if len(text) <= 1:
        return text
    before, last = (text[:-1], text[-1])
    match last:
        # last 1 chars dependance
        case "к":
            last = "ки"
        case "р":
            last = "ры"
        case "т":
            last = "ты"
        case "ф":
            last = "фы"
        case "ц":
            last = "цы"
        case "ь":
            last = "и"
        case "а":
            last = "ы"
        # case "й":
        #     last = "и"
        case _:
            # last 2 chars dependance
            before, last = (text[:-2], text[-2:])
            match last:
                case "ая":
                    last = "ие"
                case "ие":
                    last = "ия"
                case "ий":
                    last = "ие"
                case "ка":
                    last = "ках"
                case "ке":
                    last = "ках"
                case "ль":
                    last = "ли"
                case "на":
                    last = "ны"
                    return f"{before}{last}".replace("на глубины", "на глубинах", 1)
                case "ом":
                    last = "ами"
                # case "ма":
                #     last = "мы"
                case _:
                    return text
    return f"{before}{last}"


def pl(text, lang=lang, add_s=True, split=False):
    """
    plural
    :param text:
    :param lang:
    :param add_s: switch mode "each word" / "one word"
    - if True then for each word:
        - if lang is not "ru": adds "s" to each word of length > 1
        - else tries replace known Russian suffixes to plural
    - else replaces "{s}" with "s", then if lang is "ru" replaces known Russian suffixes removing "s" to plural # to do: call plru() for each word ended with {s}
    Russian suffixes
    :return:
    """
    is_ru = lang and lang != "en"
    if add_s:
        if is_ru:
            text_out = " ".join(plru(t) for t in text.split(split)) if split else plru(text)
        else:
            text_out = " ".join(f"{t}s" for t in text.split(split)) if split else f"{text}s"
    else:
        text_out = text.format(s="s")
        if is_ru:
            text_out = (
                text_out.format_map(I)
                .replace("иеs", "ия")
                .replace("ийs", "ие")
                .replace("льs", "ли")
                .replace("фs", "фы")
                .replace("цs", "цы")
            )
    return text_out


_RU = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя"
_EN = "ABVGDEËŽZIJKLMNOPRSTUFHCČŠŜʺYʹÈÛÂabvgdeëžzijklmnoprstufhcčšŝʺyʹèûâ"
_RU2EN = str.maketrans(_RU, _EN)
_EN2RU = str.maketrans(_EN, _RU)


def translit_ru_en(s: str) -> str:  # need?
    return s.translate(_RU2EN)


def translit_en_ru(s: str) -> str:
    return s.translate(_EN2RU)


def _DS_(bit, part):
    """failed correction of Veusz bug of dimension query
    bit, part will be 'rose_table' 'data'
    """

    def f_out(*args):
        return
        # return 2D array cause fatal error:
        # globals()[bit](*args)
        # array([[0]])
        # [[]]

    return f_out
