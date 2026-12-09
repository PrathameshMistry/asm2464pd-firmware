"""
Regression tests for stack placement in handmade/src/crt0.s.

On the 8051 the stack lives in internal RAM (IDATA) and grows upward:
every CALL/PUSH first increments SP, then writes to IDATA[SP].
SDCC's linker places all internal-RAM variables first and reports where
free space begins (symbol __start__stack, "Stack starts at" in firmware.mem).
If crt0.s loads SP with a fixed number that is lower than the end of those
variables, the first deep call chain silently overwrites live data.

These tests need the SDCC toolchain (sdcc + sdas8051) and make, which CI installs.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HANDMADE = ROOT / "handmade"
CRT0 = HANDMADE / "src" / "crt0.s"
sys.path.insert(0, str(ROOT / "emulate"))

pytestmark = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("sdcc", "sdas8051", "make")),
    reason="SDCC toolchain (sdcc, sdas8051) or make not installed",
)

# Same memory model as handmade/Makefile
SDCC_FLAGS = ["-mmcs51", "--model-small", "--std-c99"]
LINK_FLAGS = ["--code-loc", "0x0000", "--code-size", "0x10000",
              "--xram-loc", "0x0000", "--xram-size", "0x10000",
              "--iram-size", "0x100"]

SFR_SP = 0x81
GUARD_LEN = 0x70        # big enough that IDATA variables end above 0x72
GUARD_BYTE = 0xA5
CALL_DEPTH = 12         # nested reentrant calls -> many stack bytes

PROBE_C = f"""
#include <stdint.h>
#define GUARD_LEN {GUARD_LEN}
volatile __data uint8_t guard[GUARD_LEN];
volatile __data uint8_t depth_result;

void int0_isr(void) __interrupt(0) {{}}
void int1_isr(void) __interrupt(1) {{}}

static uint8_t depth(uint8_t n) __reentrant {{
    return n ? (uint8_t)(depth(n - 1) + 1) : 0;
}}

void main(void) {{
    uint8_t i;
    for (i = 0; i < GUARD_LEN; i++) guard[i] = {GUARD_BYTE:#04x};
    depth_result = depth({CALL_DEPTH});
    while (1) {{}}
}}
"""


def run(cmd, cwd):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{' '.join(map(str, cmd))} failed:\n{proc.stdout}\n{proc.stderr}"
    return proc


def ihx_to_bin(ihx_path: Path) -> bytes:
    data = bytearray(0x10000)
    top = 0
    for line in ihx_path.read_text().splitlines():
        if not line.startswith(":"):
            continue
        count, addr, rtype = int(line[1:3], 16), int(line[3:7], 16), int(line[7:9], 16)
        if rtype == 0:
            data[addr:addr + count] = bytes.fromhex(line[9:9 + 2 * count])
            top = max(top, addr + count)
    return bytes(data[:top])


def startup_sp(binary: bytes) -> int:
    """Value crt0 loads into SP: follow the reset LJMP, then decode instructions until MOV SP,#imm."""
    from disasm8051 import INSTRUCTIONS

    assert binary[0] == 0x02, "reset vector is not an LJMP"
    pc = (binary[1] << 8) | binary[2]
    for _ in range(16):  # crt0 sets SP within its first few instructions
        op = binary[pc]
        if op == 0x75 and binary[pc + 1] == SFR_SP:  # MOV direct,#data with direct == SP
            return binary[pc + 2]
        assert op != 0x02, f"startup code jumps away at {pc:#06x} before setting SP"
        pc += INSTRUCTIONS[op][1]
    raise AssertionError("no MOV SP,#imm in the startup code")


def linker_stack_start(mem_text: str) -> int:
    m = re.search(r"Stack starts at: 0x([0-9a-fA-F]+)", mem_text)
    assert m, "firmware.mem has no 'Stack starts at' line"
    return int(m.group(1), 16)


def last_used_iram(mem_text: str) -> int:
    """Highest IDATA address the linker gave to registers, bits or variables."""
    last = -1
    for m in re.finditer(r"^0x([0-9a-fA-F]{2}):\|(.*)\|$", mem_text, re.MULTILINE):
        base = int(m.group(1), 16)
        for i, cell in enumerate(m.group(2).split("|")):
            if cell.strip() and cell != "S":
                last = base + i
    return last


def symbol_address(map_text: str, name: str) -> int:
    m = re.search(rf"^\s*(?:[A-Z]:\s+)?([0-9A-Fa-f]{{8}})\s+{re.escape(name)}\b", map_text, re.MULTILINE)
    assert m, f"{name} not found in linker map"
    return int(m.group(1), 16)


@pytest.fixture(scope="module")
def handmade_build(tmp_path_factory):
    build_dir = tmp_path_factory.mktemp("handmade_build")
    run(["make", "-C", str(HANDMADE), f"BUILD_DIR={build_dir}", "all"], cwd=ROOT)
    return {
        "bin": (build_dir / "firmware.bin").read_bytes(),
        "mem": (build_dir / "firmware.mem").read_text(),
    }


@pytest.fixture(scope="module")
def probe_build(tmp_path_factory):
    d = tmp_path_factory.mktemp("crt0_probe")
    shutil.copy(CRT0, d / "crt0.s")
    (d / "probe.c").write_text(PROBE_C)
    run(["sdas8051", "-l", "-o", "-s", "crt0.s"], cwd=d)
    run(["sdcc", *SDCC_FLAGS, "-c", "probe.c", "-o", "probe.rel"], cwd=d)
    run(["sdcc", *SDCC_FLAGS, *LINK_FLAGS, "crt0.rel", "probe.rel", "-o", "probe.ihx"], cwd=d)
    bin_path = d / "probe.bin"
    bin_path.write_bytes(ihx_to_bin(d / "probe.ihx"))
    return {
        "bin_path": bin_path,
        "mem": (d / "probe.mem").read_text(),
        "map": (d / "probe.map").read_text(),
    }


def test_handmade_stack_pointer_comes_from_linker(handmade_build):
    sp = startup_sp(handmade_build["bin"])
    expected = linker_stack_start(handmade_build["mem"]) - 1
    assert sp == expected, (
        f"crt0.s loads SP={sp:#04x}, but the linker's stack starts at {expected + 1:#04x} "
        f"(SP should be {expected:#04x}); use __start__stack instead of a fixed value")


def test_handmade_stack_is_above_all_iram_data(handmade_build):
    sp = startup_sp(handmade_build["bin"])
    last = last_used_iram(handmade_build["mem"])
    assert sp + 1 > last, f"first stack byte {sp + 1:#04x} overlaps IDATA in use up to {last:#04x}"


def test_stack_does_not_overwrite_large_iram_data(probe_build):
    from emu import Emulator

    # Precondition: the probe really puts variables above the old fixed SP (0x72)
    last = last_used_iram(probe_build["mem"])
    assert last > 0x72, f"probe data ends at {last:#04x}; test would prove nothing"

    emu = Emulator(log_uart=False)
    emu.load_firmware(str(probe_build["bin_path"]))
    emu.reset()
    emu.run(max_instructions=20000)

    guard = symbol_address(probe_build["map"], "_guard")
    result = symbol_address(probe_build["map"], "_depth_result")
    idata = emu.memory.idata
    damaged = [hex(guard + i) for i in range(GUARD_LEN) if idata[guard + i] != GUARD_BYTE]
    assert not damaged, f"stack overwrote {len(damaged)} guard bytes at {damaged[:8]}..."
    assert idata[result] == CALL_DEPTH, f"depth_result={idata[result]}, expected {CALL_DEPTH}"
