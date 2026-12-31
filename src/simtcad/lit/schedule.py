"""Scheduler helpers: preview or write a weekly schedule (systemd user timer, launchd agent, or cron line).

Nothing is enabled automatically: files are written under ~/.simtcad/lit/schedule/ and the command
needed to activate them is printed for the user to run.
"""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path

from simtcad.lit import paths

_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def detect_backend() -> str:
    sysname = platform.system()
    if sysname == "Darwin":
        return "launchd"
    if sysname == "Linux" and shutil.which("systemctl"):
        return "systemd"
    return "cron"


def _command() -> str:
    exe = shutil.which("simtcad")
    if exe:
        return f"{exe} lit weekly"
    return f"{sys.executable} -m simtcad.cli lit weekly"


def render(backend: str = "auto", day: str = "monday", at: str = "07:00") -> dict[str, str]:
    backend = detect_backend() if backend == "auto" else backend
    day = day.lower()
    if day not in _DAYS:
        raise ValueError(f"day must be one of {_DAYS}")
    hh, mm = (int(x) for x in at.split(":"))
    cmd = _command()
    if backend == "systemd":
        service = ("[Unit]\nDescription=SimTCAD weekly literature watch and replication\n\n"
                   "[Service]\nType=oneshot\nExecStart=" + cmd + "\n")
        timer = ("[Unit]\nDescription=Weekly SimTCAD literature watch\n\n"
                 "[Timer]\nOnCalendar=" + day[:3].capitalize() + f" *-*-* {hh:02d}:{mm:02d}:00\n"
                 "Persistent=true\n\n[Install]\nWantedBy=timers.target\n")
        return {"backend": backend, "simtcad-litwatch.service": service, "simtcad-litwatch.timer": timer,
                "activate": "cp ~/.simtcad/lit/schedule/simtcad-litwatch.* ~/.config/systemd/user/ && "
                            "systemctl --user daemon-reload && systemctl --user enable --now simtcad-litwatch.timer"}
    if backend == "launchd":
        wd = (_DAYS.index(day) + 1) % 7  # launchd: Sunday = 0
        plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>org.simtcad.litwatch</string>
  <key>ProgramArguments</key>
  <array>
""" + "".join(f"    <string>{a}</string>\n" for a in cmd.split(" ")) + f"""  </array>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Weekday</key><integer>{wd}</integer>
    <key>Hour</key><integer>{hh}</integer>
    <key>Minute</key><integer>{mm}</integer>
  </dict>
  <key>StandardOutPath</key><string>{paths.lit_home() / 'litwatch.log'}</string>
  <key>StandardErrorPath</key><string>{paths.lit_home() / 'litwatch.log'}</string>
</dict>
</plist>
"""
        return {"backend": backend, "org.simtcad.litwatch.plist": plist,
                "activate": "cp ~/.simtcad/lit/schedule/org.simtcad.litwatch.plist ~/Library/LaunchAgents/ && "
                            "launchctl load ~/Library/LaunchAgents/org.simtcad.litwatch.plist"}
    if backend == "cron":
        dow = (_DAYS.index(day) + 1) % 7
        line = f"{mm} {hh} * * {dow} {cmd} >> {paths.lit_home() / 'litwatch.log'} 2>&1"
        return {"backend": backend, "crontab.txt": line + "\n",
                "activate": "crontab -e  # and add the line from ~/.simtcad/lit/schedule/crontab.txt"}
    raise ValueError(f"unknown scheduler backend {backend!r}")


def write_schedule(backend: str = "auto", day: str = "monday", at: str = "07:00") -> dict[str, str]:
    files = render(backend, day, at)
    out = paths.lit_home() / "schedule"
    out.mkdir(parents=True, exist_ok=True)
    written = {"backend": files["backend"], "activate": files["activate"]}
    for name, content in files.items():
        if name in ("backend", "activate"):
            continue
        p: Path = out / name
        p.write_text(content, encoding="utf-8")
        written[name] = str(p)
    return written
