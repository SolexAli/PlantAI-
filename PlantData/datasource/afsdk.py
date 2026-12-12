"""
Loading the PI AF SDK (the .NET library PI and AF are read through), and the few
helpers that turn its values into Python.

Two ways in, tried in this order:
  1. PIconnect (pip install PIconnect): it finds the AF SDK and loads it with pythonnet.
     Only its loader is used, so every PIconnect version works the same here.
  2. pythonnet alone (pip install pythonnet): the same search PIconnect does
     (%PIHOME%, then C:\\Program Files\\PIPC, then C:\\Program Files (x86)\\PIPC).

Nothing here is imported at home unless the data source is 'pi' or 'auto', and
nothing raises at import time: load() returns the SDK or raises SDKMissing with a
sentence an engineer can act on.
"""

import os
import sys
import threading

_lock = threading.Lock()
_sdk = None          # the loaded SDK (an SDK object) once load() succeeded
_error = None        # why loading failed (kept, so a second try is instant)

EPOCH_TICKS = 621355968000000000   # .NET ticks (100 ns since 0001-01-01) at 1970-01-01 UTC


class SDKMissing(RuntimeError):
    """The PI AF SDK (or PIconnect / pythonnet) is not available on this PC."""


class SDK:
    """The loaded .NET namespaces: AF (OSIsoft.AF) and System, plus where they came from."""

    def __init__(self, AF, System, via, piconnect_version=None):
        self.AF, self.System, self.via = AF, System, via
        self.piconnect_version = piconnect_version
        try:
            self.version = str(AF.PISystems().Version)
        except Exception:
            self.version = "unknown"

    # -- time ------------------------------------------------------------------------
    def af_time(self, ts):
        """pandas Timestamp (tz-aware) -> AFTime, exactly, in UTC (no text parsing, no local-time guessing)."""
        import pandas as pd
        ts = pd.Timestamp(ts)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        ticks = EPOCH_TICKS + ts.value // 100
        return self.AF.Time.AFTime(self.System.DateTime(ticks, self.System.DateTimeKind.Utc))

    def time_range(self, start, end):
        return self.AF.Time.AFTimeRange(self.af_time(start), self.af_time(end))

    def span(self, text):
        return self.AF.Time.AFTimeSpan.Parse(text)

    def enum(self, enum_type, value):
        """An AF enum from an int, on every pythonnet version."""
        try:
            return enum_type(int(value))
        except Exception:
            import clr  # noqa: F401  (pythonnet)
            return self.System.Enum.ToObject(clr.GetClrType(enum_type), int(value))

    def timeout(self, seconds):
        return self.System.TimeSpan(0, 0, int(seconds))


def _from_piconnect():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import PIconnect  # noqa: F401  (prints the AF SDK version once)
    AF = PIconnect.AF
    try:
        from PIconnect.AFSDK import System
    except ImportError:
        import System  # pythonnet is loaded by now
    return SDK(AF, System, "PIconnect", getattr(PIconnect, "__version__", "?"))


def sdk_folder():
    """Where the AF SDK assemblies are on this PC, or None."""
    for base in (os.getenv("PIHOME"), r"C:\Program Files\PIPC", r"C:\Program Files (x86)\PIPC"):
        if base:
            folder = os.path.join(base, "AF", "PublicAssemblies", "4.0")
            if os.path.isdir(folder):
                return folder
    return None


def _from_pythonnet():
    folder = sdk_folder()
    if folder is None:
        raise SDKMissing("The PI AF SDK is not installed on this PC (no PIPC\\AF\\PublicAssemblies\\4.0 folder). "
                         "Install PI AF Client (it is part of PI System Explorer / PI Vision setups), or ask IT.")
    import clr  # pythonnet
    if folder not in sys.path:
        sys.path.append(folder)
    clr.AddReference("OSIsoft.AFSDK")
    import System
    from OSIsoft import AF
    return SDK(AF, System, "pythonnet")


def load():
    """The SDK, loaded once. Raises SDKMissing with the reason if it can't be loaded."""
    global _sdk, _error
    with _lock:
        if _sdk is not None:
            return _sdk
        if _error is not None:
            raise SDKMissing(_error)
        if os.name != "nt":
            _error = "PI needs Windows (the AF SDK is a Windows library); this PC runs " + sys.platform + "."
            raise SDKMissing(_error)
        reasons = []
        for way in (_from_piconnect, _from_pythonnet):
            try:
                _sdk = way()
                return _sdk
            except SDKMissing as exc:
                reasons.append(str(exc))
            except ImportError as exc:
                reasons.append(f"{way.__name__[6:]}: {exc}")
            except Exception as exc:   # .NET load errors and the like
                reasons.append(f"{way.__name__[6:]}: {type(exc).__name__}: {exc}")
        _error = "Could not load the PI AF SDK. " + " | ".join(reasons)
        raise SDKMissing(_error)


def use(sdk):
    """Tests: plug in a fake SDK object instead of loading the real one."""
    global _sdk, _error
    with _lock:
        _sdk, _error = sdk, None


def reset():
    global _sdk, _error
    with _lock:
        _sdk, _error = None, None


# -- values ------------------------------------------------------------------------------
def value_of(v):
    """(number or None, state name or None) for one AFValue.

    Bad data (system states like 'Bad Input', 'I/O Timeout', 'Shutdown', 'No Data') is None.
    Digital states (ON/OFF) give their code as the number and their name as the state.
    """
    try:
        if not v.IsGood:
            return None, None
    except Exception:
        pass
    raw = v.Value
    if raw is None:
        return None, None
    if isinstance(raw, bool):
        return float(raw), None
    if isinstance(raw, (int, float)):
        return float(raw), None
    name = getattr(raw, "Name", None)          # AFEnumerationValue: a digital state
    code = getattr(raw, "Value", None)
    if name is not None and code is not None:
        try:
            return float(code), str(name)
        except (TypeError, ValueError):
            return None, str(name)
    try:
        return float(str(raw)), None             # System.Single/Decimal etc. that came through as objects
    except (TypeError, ValueError):
        return None, None                        # text tags: no number


def utc_seconds(v):
    """Seconds since 1970 UTC of one AFValue."""
    t = v.Timestamp
    try:
        return float(t.UtcSeconds)
    except Exception:
        return (int(t.UtcTime.Ticks) - EPOCH_TICKS) / 1e7
