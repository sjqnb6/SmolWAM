"""Local GPU telemetry and incident capture for the LiLa-WAM training host."""
import csv
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

OUT = Path("log/gpu_watch")
PCI = Path("/sys/bus/pci/devices")
FIELDS = ("uuid", "temperature.gpu", "utilization.gpu", "power.draw", "power.limit",
          "fan.speed", "memory.used", "clocks.sm", "clocks_event_reasons.active",
          "pcie.link.gen.current", "pcie.link.width.current")
EVENT = r"NVRM: Xid|fallen off the bus|PCIe Bus Error|AER:.*(Uncorrected|Fatal)|DPC:.*containment|critical temperature|Hardware Error:"
BOOT = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
recent = deque()
lock = threading.Lock()
last_capture = float("-inf")


def sink(name):
    handler = RotatingFileHandler(OUT / (name + ".jsonl"), maxBytes=8 << 20, backupCount=7)
    logger = logging.getLogger(name)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def record(kind, **fields):
    entry = dict(time=datetime.now().astimezone().isoformat(timespec="milliseconds"),
                 boot=BOOT, kind=kind, **fields)
    with lock:
        now = time.monotonic()
        recent.append((now, entry))
        while recent and recent[0][0] < now - 300:
            recent.popleft()
        samples.info(json.dumps(entry))
    return entry


def command(*args, timeout=6):
    try:
        proc = subprocess.run(args, capture_output=True, text=True, errors="replace",
                              timeout=timeout, env={**os.environ, "LC_ALL": "C"})
        return proc.returncode, (proc.stdout + proc.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, str(exc)


def pcie_snapshot(devices):
    data = {}
    for gpu in devices:
        for dev in (gpu.resolve(), *gpu.resolve().parents):
            if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", dev.name) or dev.name in data:
                continue
            info = {"lspci": command("lspci", "-Dvv", "-s", dev.name)[1]}
            for path in dev.glob("aer_*"):
                try:
                    info[path.name] = path.read_text().strip()
                except OSError as exc:
                    info[path.name] = str(exc)
            data[dev.name] = info
    return data


def capture(trigger, before, devices):
    def save(phase, **details):
        incidents.info(json.dumps(dict(trigger=trigger, phase=phase, **details)))

    save("before", samples=before)
    save("pci", devices=pcie_snapshot(devices))
    for dev in devices:
        save("nvidia-smi", bus=dev.name, result=command("nvidia-smi", "-i", dev.name, "-q"))
    if shutil.which("ipmitool"):
        save("bmc", result=command("ipmitool", "sel", "elist", "last", "30", timeout=10))
    time.sleep(45)
    save("kernel", result=command("journalctl", "-k", "-b", "--no-pager", "-o", "short-iso-precise",
                                  "--since", "@" + str(int(datetime.fromisoformat(trigger["time"]).timestamp()) - 300),
                                  "-n", "1200", "--grep", "NVRM|nvidia|PCIe|AER:|DPC:|thermal|Hardware Error"))
    with lock:
        after = [item for _, item in recent if item["time"] >= trigger["time"]]
    save("after", samples=after)


def incident(entry, devices):
    global last_capture
    with lock:
        now = time.monotonic()
        if now - last_capture < 120:
            return
        last_capture = now
        before = [item for _, item in recent]
    threading.Thread(target=capture, args=(entry, before, devices), daemon=True).start()


def watch_kernel(devices):
    args = ["journalctl", "-k", "-b", "-f", "-n", "0", "--no-pager",
            "-o", "short-iso-precise", "--grep", EVENT]
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True, errors="replace") as proc:
        for line in proc.stdout:
            incident(record("kernel_event", message=line.rstrip()), devices)
    raise RuntimeError("kernel event stream exited")


def sample(dev, devices):
    bus = dev.name
    failing = False
    cycles = 0
    while True:
        start = time.monotonic()
        rc, output = command("nvidia-smi", "-i", bus, "--query-gpu=" + ",".join(FIELDS),
                             "--format=csv,noheader,nounits")
        values = next(csv.reader(output.splitlines(), skipinitialspace=True), [])
        if rc or len(values) != len(FIELDS) or not values[0].startswith("GPU-"):
            entry = record("query_error", bus=bus, status=rc, detail=output[:1200])
            if not failing:
                incident(entry, devices)
            failing = True
        else:
            record("gpu", bus=bus, **dict(zip(FIELDS, values)))
            if cycles % 3 == 0 or failing:
                rc, output = command("nvidia-smi", "-i", bus, "--query-compute-apps=pid,process_name,used_memory",
                                     "--format=csv,noheader,nounits")
                record("processes", bus=bus, status=rc, pid_name_mib=output[:8000])
            failing = False
        cycles += 1
        time.sleep(max(0, (30 if failing else 5) - (time.monotonic() - start)))


if __name__ == "__main__":
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    samples = sink("timeline")
    incidents = sink("incidents")
    devices = sorted(p for p in PCI.iterdir() if (p / "vendor").read_text().strip() == "0x10de"
                     and (p / "class").read_text().startswith("0x03"))
    if not devices:
        raise RuntimeError("no NVIDIA display or compute controller found")
    record("startup", buses=[p.name for p in devices], kernel=platform.release(),
           driver=Path("/proc/driver/nvidia/version").read_text().strip(),
           ipmitool=shutil.which("ipmitool"))
    for dev in devices:
        threading.Thread(target=sample, args=(dev, devices), daemon=True).start()
    threading.Thread(target=lambda: record("pci_baseline", devices=pcie_snapshot(devices)), daemon=True).start()
    watch_kernel(devices)
