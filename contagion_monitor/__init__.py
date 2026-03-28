from .config import MonitorConfig

__all__ = ["MonitorConfig", "ContagionMonitor"]


def __getattr__(name):
    if name == "ContagionMonitor":
        from .pipeline import ContagionMonitor
        return ContagionMonitor
    raise AttributeError(name)
