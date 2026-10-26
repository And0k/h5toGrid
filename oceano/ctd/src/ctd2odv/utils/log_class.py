
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from inspect import currentframe
from pathlib import Path

from colorama import Back, Fore, Style

# Logging

@dataclass(repr=False)  # , slots=True
class Message:
    # __slots__ = ('fmt', 'args')
    fmt: str
    args: tuple

    def __str__(self):
        try:
            return self.fmt.format(*self.args) if self.args else self.fmt
        except KeyError:  # allow dict argument
            try:
                return self.fmt.format_map(self.args[0])
            except IndexError:
                return (
                    self.fmt
                    + "\n- Bad format string!\n"
                    + (f"Logging arguments: {self.args}" if len(self.args) else "")
                )
        except (TypeError, IndexError):
            print(
                "Logging error due to wrong format string:",
                self.fmt,
                "for arguments:",
                self.args,
            )
            raise


class LoggingContextFilter(logging.Filter):
    # https://docs.python.org/3/howto/logging-cookbook.html

    def filter(self, record):
        # First frame is the file in which this class is defined.
        frame = currentframe().f_back
        try:
            # Walk back through multiple levels of logging.
            while (
                "logging" in frame.f_code.co_filename
                or frame.f_code.co_name.startswith(("log", "<module>"))
            ):
                # print(frame.f_code.co_filename, frame.f_code.co_name)
                frame = frame.f_back
        except:
            pass
        # Create the overrides
        # record.filename = full_name
        record.funcName = frame.f_code.co_name
        record.lineno = frame.f_lineno
        return True


class LoggingStyleAdapter(logging.LoggerAdapter):
    """
    Uses str.format() style in logging messages. Usage:
    logger = LoggingStyleAdapter(logging.getLogger(__name__))
    also prepends message with [self.extra['id']]
    """

    def __init__(self, logger, extra=None):
        if isinstance(logger, str):
            logger = logging.getLogger(logger)
        f = LoggingContextFilter()
        logger.addFilter(f)

        self.message = Message("", ())
        super().__init__(logger, extra or {})

    def process(self, msg, kwargs):
        try:
            extra_id = self.extra["id"]
        except KeyError:
            return msg, kwargs
        else:
            return f"[{extra_id}] {msg}", kwargs

    def log(self, level, msg, *args, **kwargs):
        if self.isEnabledFor(level):
            self.message.fmt, kwargs = self.process(msg, kwargs)
            self.message.args = args
            self.logger._log(level, self.message, (), **kwargs)


# Formatter for our StreamHandler

class ColoredFormatter(logging.Formatter):
    """Colored log formatter."""

    def __init__(
        self, *args, colors: dict[str, str] | None = None, **kwargs
    ) -> None:
        """Initialize the formatter with specified format strings."""

        super().__init__(*args, **kwargs)

        self.colors = colors if colors else {}

    def format(self, record) -> str:
        """Format the specified record as text."""

        record.log_color = self.colors.get(record.levelname, "")
        record.reset = Style.RESET_ALL

        record.cyan = Fore.CYAN
        record.blue = Fore.BLUE

        return super().format(record)


colorable_format = "{}{{asctime}} {}{{funcName:10}}{}: {}{{message}}{}\t"  # "{}" to insert colors

formatter = ColoredFormatter(
    colorable_format.format(
        *[f"{{{clr}}}" for clr in ["cyan", "blue", "cyan", "log_color", "reset"]]
    ),  # old: "{asctime} |{color} {levelname:8} {reset}| {name} | {message}",
    style="{",
    datefmt="%Y-%m-%d %H:%M:%S",
    colors={
        "DEBUG": Fore.CYAN,
        "INFO": Fore.GREEN,
        "WARNING": Fore.YELLOW,
        "ERROR": Fore.RED,
        "CRITICAL": Fore.RED + Back.WHITE + Style.BRIGHT,
        # "cyan": "\x1b[36m",
        # "blue": "\x1b[34m",
        # "reset": "\x1b[0m",
    },
)


def styled_logger(name="", level: int = logging.DEBUG) -> LoggingStyleAdapter:
    """
    Creates and returns a styled logger.
    This function sets up a logger with a specified name and logging level.
    If no handlers are attached to the logger, it adds a StreamHandler with
    a custom formatter. The logger is then wrapped in a `LoggingStyleAdapter`
    to provide styled logging.
    :param name: The name of the logger.
    Use __name__ to get a module-specific logger, or use the default "" to get the root logger.
    :param level: The logging level to set for the logger. Defaults to logging.DEBUG.
    :return: A styled logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Add handler only to root logger + check that the it has no handlers
    if not name and not logger.hasHandlers():
        # logger.handlers[:] = []
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    lf = LoggingStyleAdapter(logger)
    return lf


def add_file_handler(logger, dir: Path | None = None, name: Path|bool = None, level=logging.DEBUG):
    """
    Add `FileHandler`: to log messages to a file
    :param name: file name: use `{date}` in `name` to add starting date in format `%Y%m%d_%H%M`.
    If `None`, name will be only date.
    :return: log file path
    """
    try:  # Get actual logger in case the input "logger" is a LoggingStyleAdapter:
        logger = logger.logger
    except AttributeError:
        pass
    # Remove existing handlers
    for handler in logger.handlers[:]:  # Copy to avoid modifying while iterating
        if not isinstance(handler, logging.FileHandler):
            continue
        logger.removeHandler(handler)

    date = f"{datetime.now():%Y%m%d_%H%M}"
    name = f"{date}.log" if name is None else name.format(date=date)
    file = (dir / name) if dir else name
    handler = logging.FileHandler(file)
    handler.setLevel(level)  # Set the handler level

    # Define the log message format
    formatter = logging.Formatter(
        colorable_format.format(*[""]*10),  # removes color placeholders and converts {{ }} to {}
        # "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        style="{",
        # datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)  # Attach the formatter to the handler
    logger.addHandler(handler)
    return file
