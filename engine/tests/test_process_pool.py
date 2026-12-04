import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tennis_engine import process_pool


def square_with_pid(value):
    return value * value, os.getpid()


def crash_in_helper(job):
    value, parent = job
    if value == 2 and os.getpid() != parent:
        os._exit(3)
    return value


@pytest.fixture(autouse=True)
def fresh_pool():
    process_pool.shutdown()
    process_pool._disabled = False
    yield
    process_pool.shutdown()


def test_helpers_return_results_in_order_from_other_processes():
    process_pool.start(2)
    results = process_pool.map_ordered(square_with_pid, [np.float64(i) for i in range(6)])
    assert [value for value, _ in results] == [i * i for i in range(6)]
    assert all(pid != os.getpid() for _, pid in results)


def test_a_crashed_helper_falls_back_to_this_process():
    process_pool.start(1)
    assert process_pool.map_ordered(crash_in_helper, [(i, os.getpid()) for i in range(4)]) == [0, 1, 2, 3]


def test_without_helpers_work_runs_locally():
    assert process_pool.map_ordered(square_with_pid, [3, 4]) == [(9, os.getpid()), (16, os.getpid())]


def test_helpers_do_not_import_an_unguarded_main_script(tmp_path):
    marker = tmp_path / "ran"
    script = tmp_path / "unguarded.py"
    script.write_text(
        "from pathlib import Path\n"
        f"marker = Path({str(marker)!r})\n"
        "marker.write_text(marker.read_text() + 'x' if marker.exists() else 'x')\n"
        "import math\n"
        "from tennis_engine import process_pool\n"
        "process_pool.start(2)\n"
        "print(process_pool.map_ordered(math.sqrt, [1., 4., 9.]), len(process_pool._helpers))\n"
    )
    engine = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, cwd=engine,
                            env={**os.environ, "PYTHONPATH": str(engine)}, timeout=60, check=True)
    assert result.stdout.strip() == "[1.0, 2.0, 3.0] 2"
    assert marker.read_text() == "x"
