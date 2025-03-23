"""
========================================================================================================================
LOGGING UTILITY FUNCTIONS
========================================================================================================================
Description:
------------
This module contains the functions to format and set up logging
"""

import logging
import os
from typing import Optional, Any


class LogColors:
    """ANSI color codes for terminal output"""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"

    # Regular colors
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"

    # Bright colors
    BRIGHT_BLACK = "\033[90m"
    BRIGHT_RED = "\033[91m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_BLUE = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"
    BRIGHT_CYAN = "\033[96m"
    BRIGHT_WHITE = "\033[97m"

    # Background colors
    BG_BLACK = "\033[40m"
    BG_RED = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_YELLOW = "\033[43m"
    BG_BLUE = "\033[44m"
    BG_MAGENTA = "\033[45m"
    BG_CYAN = "\033[46m"
    BG_WHITE = "\033[47m"


class LogFormatter(logging.Formatter):
    """Custom log formatter with colors and improved formatting"""

    def __init__(
        self,
        color_enabled: bool = True,
        show_time: bool = True,
        show_level: bool = True,
    ):
        self.color_enabled = color_enabled
        self.show_time = show_time
        self.show_level = show_level

        self.level_colors = {
            logging.DEBUG: (LogColors.BRIGHT_BLACK, "DEBUG"),
            logging.INFO: (LogColors.BRIGHT_BLUE, "INFO"),
            logging.WARNING: (LogColors.BRIGHT_YELLOW, "WARN"),
            logging.ERROR: (LogColors.BRIGHT_RED, "ERROR"),
            logging.CRITICAL: (f"{LogColors.BG_RED}{LogColors.WHITE}", "CRITICAL"),
        }

        # Define base format
        fmt = ""
        if show_time:
            fmt += "%(time_format)s - "
        if show_level:
            fmt += "%(level_format)s - "
        fmt += "%(message)s"

        super().__init__(fmt)

    def format(self, record: logging.LogRecord) -> str:
        # Format time
        if self.show_time:
            time_str = self.formatTime(record)
            if self.color_enabled:
                record.time_format = (
                    f"{LogColors.BRIGHT_BLACK}{time_str}{LogColors.RESET}"
                )
            else:
                record.time_format = time_str
        else:
            record.time_format = ""

        # Format level with color
        if self.show_level:
            color, level_name = self.level_colors.get(
                record.levelno, (LogColors.RESET, record.levelname)
            )
            if self.color_enabled:
                record.level_format = f"{color}{level_name:8s}{LogColors.RESET}"
            else:
                record.level_format = f"{level_name:8s}"
        else:
            record.level_format = ""

        # Apply the base formatter
        result = super().format(record)

        # Strip color codes for file output if colors are disabled
        if not self.color_enabled:
            # This is a simple approach - for production you might want a more robust ANSI code stripper
            for color_code in vars(LogColors).values():
                if isinstance(color_code, str) and color_code.startswith("\033"):
                    result = result.replace(color_code, "")

        return result


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    show_time: bool = False,
    show_level: bool = False,
) -> logging.Logger:
    """Set up logging with colors and custom formatting"""

    log_level = getattr(logging, level.upper())
    logger = logging.getLogger("microstructure")

    # Prevent propagation to the root logger
    logger.propagate = False

    # Clear all existing handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    # Set the logger level
    logger.setLevel(log_level)

    # Console handler with colors
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_formatter = LogFormatter(
        color_enabled=True, show_time=show_time, show_level=show_level
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # File handler if requested (without colors)
    if log_file:
        # Create directory if needed
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_formatter = LogFormatter(
            color_enabled=False, show_time=True, show_level=True
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        logger.info(f"Logging to file: {log_file}")

    return logger


def log_logo(logger: logging.Logger) -> None:
    art = """\n \n \n \n
                         __  __ _                    _                   _                  
                        |  \/  (_) ___ _ __ ___  ___| |_ _ __ _   _  ___| |_ _   _ _ __ ___ 
                        | |\/| | |/ __| '__/ _ \/ __| __| '__| | | |/ __| __| | | | '__/ _ \\
                        | |  | | | (__| | | (_) \__ \ |_| |  | |_| | (__| |_| |_| | | |  __|
                        |_|__|_|_|\___|_|  \___/|___/\__|_|   \__,_|\___|\__|\__,_|_|  \___|
                         / ___| ___ _ __   ___ _ __ __ _| |_ ___  _ __                      
                        | |  _ / _ \ '_ \ / _ \ '__/ _` | __/ _ \| '__|                     
                        | |_| |  __/ | | |  __/ | | (_| | || (_) | |                        
                         \____|\___|_| |_|\___|_|  \__,_|\__\___/|_|
    \n \n \n                      
    """
    logger.info(art)


# Enhanced logging functions
def log_header(logger: logging.Logger, text: str) -> None:
    """Log a header with large, bold text to separate major sections"""
    spacer = "\n"
    logger.info(
        f"{spacer}{LogColors.BOLD}{LogColors.BRIGHT_GREEN}{text.upper()}{LogColors.RESET}{spacer}"
    )


def log_subheader(logger: logging.Logger, text: str) -> None:
    """Log a subheader with bold text for subsections"""
    spacer = "\n"
    logger.info(
        f"{spacer}{LogColors.BOLD}{LogColors.BRIGHT_CYAN}{text}{LogColors.RESET}{spacer}"
    )


def log_spacer(logger: logging.Logger, n_spaces: int) -> None:
    spacer = "\n" * n_spaces
    logger.info(f"{spacer}")


def log_progress(
    logger: logging.Logger, current: int, total: int, prefix: str = ""
) -> None:
    """
    Log a progress indicator with a visual bar

    Args:
        logger: Logger instance
        current: Current progress value
        total: Total target value
        prefix: Text to show before the progress bar
    """
    percentage = 100 * (current / total)
    bar_length = 30
    filled_length = int(bar_length * current // total)
    bar = "█" * filled_length + "░" * (bar_length - filled_length)

    message = f"{LogColors.BRIGHT_YELLOW}{prefix} {current}/{total} {bar} {percentage:.1f}%{LogColors.RESET}"
    logger.info(message)


def log_success(logger: logging.Logger, message: str) -> None:
    """Log a success message with a checkmark"""
    logger.info(f"{LogColors.BRIGHT_GREEN}✓ {message}{LogColors.RESET}")


def log_config(logger: logging.Logger, key: str, value: Any) -> None:
    """Log a configuration parameter with highlighting"""
    logger.info(
        f"{LogColors.BRIGHT_CYAN}{key}: {LogColors.BRIGHT_WHITE}{value}{LogColors.RESET}"
    )


def log_data(logger: logging.Logger, message: str) -> None:
    """Log data information with distinctive coloring"""
    logger.info(f"{LogColors.BRIGHT_MAGENTA}{message}{LogColors.RESET}")


def log_file(logger: logging.Logger, path: str, operation: str = "Saved") -> None:
    """Log file operations with the full path highlighted"""
    base_dir = os.path.dirname(path)
    filename = os.path.basename(path)
    logger.info(
        f"{LogColors.BRIGHT_YELLOW}{operation}: {LogColors.BRIGHT_BLACK}{base_dir}/{LogColors.BRIGHT_WHITE}{filename}{LogColors.RESET}"
    )
