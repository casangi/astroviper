"""The thread rule of processing_functions/AGENTS.md, checked on the source.

A C++ kernel given a thread count below 1 runs one thread, never
std::thread::hardware_concurrency(). Only the vendored pocketfft, whose own
count of 0 means the hardware concurrency, names it, and the alternative
kernels' ``available_cpus()``, the cap of a count at the process's CPUs where
its affinity mask cannot be read."""

from pathlib import Path

SOURCE = Path(__file__).resolve().parents[3] / "src/astroviper"
#: The trees of the kernel sources, relative to SOURCE.
TREES = ["processing_functions", "_kernels"]
#: The vendored files that may name hardware_concurrency, relative to SOURCE.
VENDORED = ["processing_functions/include/pocketfft_hdronly.h"]
#: The definition whose body may name it, in the alternative kernels only.
CAP = "int available_cpus() {"


def _text(source):
    return (SOURCE / source).read_bytes().decode("latin-1")


def _outside_the_cap(text):
    """``text`` without the bodies of its ``available_cpus()`` definitions."""
    parts = []
    while CAP in text:
        head, text = text.split(CAP, 1)
        parts.append(head)
        depth = 1
        for index, character in enumerate(text):
            depth += {"{": 1, "}": -1}.get(character, 0)
            if depth == 0:
                text = text[index + 1 :]
                break
    return "".join(parts) + text


def test_no_kernel_source_names_the_hardware_concurrency():
    sources = sorted(
        path.relative_to(SOURCE).as_posix()
        for tree in TREES
        for path in (SOURCE / tree).rglob("*")
        if path.suffix in {".cpp", ".hpp", ".h"}
    )
    assert set(VENDORED) <= set(sources), SOURCE
    capped = [s for s in sources if CAP in _text(s)]
    assert capped and all(s.startswith("_kernels/") for s in capped), capped
    named = [
        source
        for source in sources
        if source not in VENDORED
        and "hardware_concurrency" in _outside_the_cap(_text(source))
    ]
    assert not named, "hardware_concurrency in:\n" + "\n".join(named)
