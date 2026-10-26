from .log_class import styled_logger

lf = styled_logger()  # __name__


# def log_bads(df, ok_p, msg):
#     n_ok = ok_p.sum()
#     len_p = ok_p.size
#     if n_ok != len_p:
#         lf.info(f"{msg}: {n_ok}/{len_p} rows{'!' if n_ok < len_p / 10 else ''}")
#         return df.loc[ok_p, :]


def del_bad_and_log(df, ok_p, msg):
    n_ok = ok_p.sum()
    len_p = ok_p.size
    if n_ok != len_p:
        lf.info(f"{msg}: {n_ok}/{len_p} rows{'!' if n_ok < len_p / 10 else ''}")
        return df.loc[ok_p, :]
    else:
        return df


def rename_col_with_logging(df, col, cor, pre=""):
    try:
        df.rename(columns={col: cor}, inplace=True, errors="raise")
        lf.warning(f'{pre}corrected metadata column name: "{col}" to "{cor}"')
    except KeyError:
        pass  # Ok: неправильного названия колонки не было


def find_field_or_ask(d, field, description, n_letters=None, pre="", b_ask=True):
    """
    Поиск альтернативной колонки в `df` для `field` и переименование ее в `field`
    (применяется, если среди колонок `df` не найдено требуемого поля `field`):
    1. Попытка найти колонку `df`, начинающуюся с первых `n_letters` букв `field`
    любым регистром и переименовываем ее в требуемое название
    2. При неудаче запрос пользователя ввести данные для `field` самому
    :param d:
    :param field:
    :param description: описание данных, которые необходимо ввести, если колонки не будет найдено
    :param n_letters: количество первых букв для сравнения, defaults to None
    :param b_ask: запрашивать ли пользователя данные колонки, если так, defaults to True
    :param pre: комментарий в сообщении при переименовании, defaults to ""
    :raises NameError: если больше одной колонки имеют имя `field[:n_letters]` (без учета регистра)
    :return: первое значение из искомой колонки или введенное пользователем значение
    Note: if renaming columns, then `df` will be modified
    """
    k_ok = [k for k in d.keys() if k.title().startswith(field[:n_letters])]
    n_ok = len(k_ok)
    if n_ok > 1:  # Check that exist one matched key
        raise NameError(
            f"No metadata columns for {field}: "
            f"tried {field[:n_letters]} but it matches more than 1 column: {k_ok}"
        )
    elif n_ok == 1:  # Rename
        val = d.pop(k_ok[0])
        d[field] = val
        lf.info(f"{pre}Renamed {k_ok[0]} to {field}")
        return val
    else:  # Ask user
        if b_ask:
            print(f"Введите {field}: {description}")
            out = input(f"Введите {description} и нажмите enter:")
            lf.info(f"User input ({description}): {out}")
            return out
        return None


def find_col_or_ask(df, field, description, n_letters=None, pre="", b_ask=True):
    """
    Поиск альтернативной колонки в `df` для `field` и переименование ее в `field`
    (применяется, если среди колонок `df` не найдено требуемого поля `field`):
    1. Попытка найти колонку `df`, начинающуюся с первых `n_letters` букв `field`
    любым регистром и переименовываем ее в требуемое название
    2. При неудаче запрос пользователя ввести данные для `field` самому
    :param df:
    :param field:
    :param description: описание данных, которые необходимо ввести, если колонки не будет найдено
    :param n_letters: количество первых букв для сравнения, defaults to None
    :param b_ask: запрашивать ли пользователя данные колонки, если так, defaults to True
    :param pre: комментарий в сообщении при переименовании, defaults to ""
    :raises NameError: если больше одной колонки имеют имя `field[:n_letters]` (без учета регистра)
    :return: первое значение из искомой колонки или введенное пользователем значение
    Note: if renaming columns, then `df` will be modified
    """
    b_ok = df.columns.str.title().str.startswith(field[:n_letters])
    n_ok = b_ok.sum()
    if n_ok > 1:  # Check that exist one matched column
        raise NameError(
            f"No metadata columns for {field}: "
            f"tried {field[:n_letters]} but it matches more than 1 column: {df.columns[b_ok]}"
        )
    elif n_ok == 1:
        rename_col_with_logging(df, df.columns[b_ok][0], field, pre)
        return df.at[df.index[0], field]
    else:
        if b_ask:
            print(f"Введите {field}: {description}")
            out = input(f"Введите {description} и нажмите enter:")
            lf.info(f"User input ({description}): {out}")
            return out
        return None


def find_cols_or_ask(df, fields_description, n_letters=None, pre="", b_ask=True):
    meta_in = {}
    for field, description in fields_description.items():
        if field in df.columns:
            continue
        _ = find_col_or_ask(df, field, description, n_letters, pre=pre, b_ask=b_ask)
        # если колонка не появилась в df_meta, значит она введена вручную, сохраним эти данные
        if field not in df.columns:
            meta_in[field] = str(_)
    if meta_in:
        lf.info(f"Obtained metadata inputted manually: {meta_in}")
        df = df.assign(**meta_in)
    return df


def log_station_statistics(df, meta, prefix, order_precision):
    """
    Log station data statistics
    """
    df_data = df[[col for col in df.columns if col not in meta]]
    for tried in [False, True]:  # repeat after warning if need
        try:
            min_max = {  # remove units from key and round values to make log record shorter
                k.split(" (", 1)[0]: (lambda pr: [round(v_min, pr), round(v_max, pr)])(order_precision[k])
                for (k, v_min), v_max in zip(df_data.min().items(), df_data.max().values.tolist())
            }
            break
        except KeyError:
            not_known_cols = set(df_data).difference(order_precision)
            if not_known_cols:
                lf.error(f"Not known cols: {list(not_known_cols)}, deleting...")
                for col in not_known_cols:
                    del df[col]

    min_max_datetime = (
        " - ".join(df.iloc[[0, -1], df.columns.get_indexer(["Datetime"])].astype(str).values.flatten())
        if "Datetime" in df.columns
        else meta["Datetime"]
    )
    lf.info(f"{prefix}{min_max_datetime}, {len(df)} rows, min & max: {min_max}")


def custom_color(val: float) -> str:
    """
    Apply CSS gradient based on value.

    :param val: Cell value
    :return: CSS style string for background color
    """
    red = int(255 * (1 - val))  # Decrease red as value increases
    green = int(255 * val)      # Increase green as value increases
    return (red, green, 100)
