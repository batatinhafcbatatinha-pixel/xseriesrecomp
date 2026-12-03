"""Pad routes: a title-agnostic description (JSON) -> a pad tape (JSONL).

The tape has the format the runtime's pad recorder writes and its replay
reads (VICTORY_PAD_RECORD / VICTORY_PAD_REPLAY, diagnostics builds): one line
per change, ``{"t","slot","connected","buttons","lt","rt","lx","ly","rx","ry"}``
with raw XInput values (sticks -32768..32767, triggers 0..255, buttons a
bit mask). ``t`` counts seconds from the title's first pad read.

A route file is::

    {"name": "...", "bind": {"interact": "A", ...},          # optional
     "steps": [ {"hold": 5, "ly": 1.0},                       # stick -1..1
                {"sweep": 10, "axis": "rx", "amp": 1.0, "period": 2.0},
                {"tap": "interact", "hold": 0.15},            # button name or bind
                {"wait": 3},
                {"repeat": 4, "steps": [...]}, {"include": "walk"} ] }

Stick/trigger keys: lx ly rx ry (-1..1), lt rt (0..1). ``buttons`` is a list
of names held during a ``hold``. Logical names (``interact``, ``accelerate``)
are mapped by ``bind`` to XInput names, so the boss rebinds a route to a
title without editing steps.
"""
import json
import math
import os

BUTTONS = {
    "UP": 0x0001, "DOWN": 0x0002, "LEFT": 0x0004, "RIGHT": 0x0008,
    "START": 0x0010, "BACK": 0x0020, "LS": 0x0040, "RS": 0x0080,
    "LB": 0x0100, "RB": 0x0200, "A": 0x1000, "B": 0x2000, "X": 0x4000, "Y": 0x8000,
}
DEFAULT_BIND = {
    "interact": "A", "confirm": "A", "cancel": "B", "jump": "A", "sprint": "LS",
    "menu": "START", "map": "BACK", "enter_vehicle": "Y", "handbrake": "RB",
}
STICKS = ("lx", "ly", "rx", "ry")
TRIGGERS = ("lt", "rt")
RATE = 60.0  # samples a second while a sweep moves; holds emit on change only

HERE = os.path.dirname(os.path.abspath(__file__))
ROUTE_DIR = os.path.join(HERE, "routes")


class RouteError(ValueError):
    pass


def _button_mask(names, bind):
    mask = 0
    for n in names:
        key = bind.get(n, n)
        if key not in BUTTONS:
            raise RouteError(f"unknown button {n!r}")
        mask |= BUTTONS[key]
    return mask


def _stick(v):
    v = max(-1.0, min(1.0, float(v)))
    return int(round(v * 32767)) if v >= 0 else int(round(v * 32768))


def _trig(v):
    return int(round(max(0.0, min(1.0, float(v))) * 255))


def load(name_or_path):
    path = name_or_path
    if not os.path.exists(path):
        path = os.path.join(ROUTE_DIR, name_or_path + ".json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _walk(steps, bind, out, state, depth=0):
    """Appends (t0, t1, pad-dict-or-callable) segments to out; advances state['t']."""
    if depth > 16:
        raise RouteError("steps nested too deep")
    for s in steps:
        if "include" in s:
            _walk(load(s["include"])["steps"], bind, out, state, depth + 1)
        elif "repeat" in s:
            for _ in range(int(s["repeat"])):
                _walk(s["steps"], bind, out, state, depth + 1)
        elif "wait" in s:
            out.append((state["t"], state["t"] + float(s["wait"]), {}, None))
            state["t"] += float(s["wait"])
        elif "tap" in s:
            hold = float(s.get("hold", 0.15))
            names = s["tap"] if isinstance(s["tap"], list) else [s["tap"]]
            out.append((state["t"], state["t"] + hold, {"buttons": _button_mask(names, bind)}, None))
            gap = float(s.get("after", 0.25))
            out.append((state["t"] + hold, state["t"] + hold + gap, {}, None))
            state["t"] += hold + gap
        elif "hold" in s:
            d = float(s["hold"])
            pad = {k: s[k] for k in STICKS + TRIGGERS if k in s}
            pad["buttons"] = _button_mask(s.get("buttons", []), bind)
            out.append((state["t"], state["t"] + d, pad, None))
            state["t"] += d
        elif "sweep" in s:
            d = float(s["sweep"])
            axis = s.get("axis", "rx")
            if axis not in STICKS:
                raise RouteError(f"sweep axis {axis!r}")
            amp, period = float(s.get("amp", 1.0)), float(s.get("period", 2.0))
            shape = s.get("shape", "sine")
            if shape not in ("sine", "square"):
                raise RouteError(f"sweep shape {shape!r}")
            base = {k: s[k] for k in STICKS + TRIGGERS if k in s and k != axis}
            base["buttons"] = _button_mask(s.get("buttons", []), bind)
            out.append((state["t"], state["t"] + d, base, (axis, amp, period, shape)))
            state["t"] += d
        else:
            raise RouteError(f"unknown step {sorted(s)}")


def build(route, bind=None, slot=0, start_delay=0.0):
    """Route dict -> list of tape events (dicts), time ordered, change-only."""
    b = dict(DEFAULT_BIND)
    b.update(route.get("bind", {}))
    b.update(bind or {})
    segs, state = [], {"t": float(start_delay)}
    _walk(route["steps"], b, segs, state)
    events = []
    for k in range(4):
        events.append({"t": 0.0, "slot": k, "connected": k == slot, "buttons": 0,
                       "lt": 0, "rt": 0, "lx": 0, "ly": 0, "rx": 0, "ry": 0})
    last = events[slot].copy()

    def emit(t, pad):
        nonlocal last
        cur = {"t": round(t, 4), "slot": slot, "connected": True, "buttons": pad.get("buttons", 0),
               "lt": _trig(pad.get("lt", 0)), "rt": _trig(pad.get("rt", 0)),
               "lx": _stick(pad.get("lx", 0)), "ly": _stick(pad.get("ly", 0)),
               "rx": _stick(pad.get("rx", 0)), "ry": _stick(pad.get("ry", 0))}
        if cur == {**last, "t": cur["t"]}:
            return
        last = cur
        events.append(cur)

    for t0, t1, pad, sweep in segs:
        if sweep is None:
            emit(t0, pad)
            continue
        axis, amp, period, shape = sweep
        n = max(1, int(round((t1 - t0) * RATE)))
        for i in range(n):
            t = t0 + i / RATE
            ph = math.sin(2 * math.pi * (t - t0) / period)
            v = amp * (ph if shape == "sine" else (1.0 if ph >= 0 else -1.0))
            emit(t, {**pad, axis: v})
    # release everything at the end
    emit(state["t"], {})
    return events, state["t"]


def to_jsonl(events):
    return "".join(json.dumps(e, separators=(",", ":")) + "\n" for e in events)


def parse_tape(text):
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def describe(events):
    """Short summary of a tape: duration, changes, button presses, slots."""
    by_slot = {}
    for e in events:
        by_slot.setdefault(e["slot"], []).append(e)
    dur = max((e["t"] for e in events), default=0.0)
    presses = 0
    prev = 0
    for e in by_slot.get(0, []):
        presses += bin(e["buttons"] & ~prev).count("1")
        prev = e["buttons"]
    return {"changes": len(events), "seconds": dur, "button_presses": presses,
            "slots": sorted(by_slot)}


def list_routes():
    return sorted(f[:-5] for f in os.listdir(ROUTE_DIR) if f.endswith(".json"))
