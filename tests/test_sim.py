from __future__ import annotations

import logging
import sys

import pytest
import xarray

from openlifu.bf import Pulse, Sequence
from openlifu.geo.point import Point
from openlifu.plan import Protocol
from openlifu.sim import SimSetup, kwave_if, run_simulation
from openlifu.xdc import Transducer


@pytest.mark.skipif(
    sys.platform == 'darwin',
    reason=(
        "This test is skipped on macOS due to some unresolved known issues with kwave."
        " See https://github.com/OpenwaterHealth/OpenLIFU-python/pull/259#issuecomment-2923230777"
    )
)
def test_run_simulation_runs(caplog: pytest.LogCaptureFixture):
    """Test that run_simulation can run and outputs something of the correct type."""

    transducer = Transducer.gen_matrix_array(nx=2, ny=2, pitch=2, kerf=.5, units="mm", sensitivity=1e5)
    dt = 2e-7
    sim_setup = SimSetup(
        dt=dt,
        t_end=3*dt, # only 3 time steps. we just want to test that the simulation code can run
        x_extent=(-10,10),
        y_extent=(-10,10),
        z_extent=(-2,10),
    )
    pulse = Pulse(frequency=400e3, duration=1/400e3)
    protocol = Protocol(
        pulse=pulse,
        sequence=Sequence(),
        sim_setup=sim_setup
    )
    coords = sim_setup.get_coords()
    default_seg_method = protocol.seg_method
    params = default_seg_method.ref_params(coords)
    delays, apod = protocol.beamform(arr=transducer, target=Point(position=(0,0,50)), params=params)
    delays[:] = 0.0
    apod[:] = 1.0


    prev_disable = logging.root.manager.disable
    logging.disable(logging.NOTSET)
    try:
        with caplog.at_level(logging.INFO):
            dataset = run_simulation(
                arr=transducer,
                params=params,
                delays=delays,
                apod= apod,
                freq = pulse.frequency,
                cycles = 1,
                dt=protocol.sim_setup.dt,
                t_end=protocol.sim_setup.t_end,
                amplitude = 1,
                gpu = False,
            )
    finally:
        logging.disable(prev_disable)

    assert isinstance(dataset, xarray.Dataset)
    assert 'p_max' in dataset
    assert 'p_min' in dataset
    assert 'intensity' in dataset
    assert any("computational grid size:" in msg for msg in caplog.messages)


def test_sanitize_kwave_logging_normalizes_kwave_records():
    """Verify malformed k-wave log records format cleanly without affecting other loggers."""
    root_logger = logging.getLogger()
    before_filters = list(root_logger.filters)

    kwave_bad = logging.LogRecord(
        name="root",
        level=logging.INFO,
        pathname="/env/site-packages/kwave/kWaveSimulation_helper/expand_grid_matrices.py",
        lineno=268,
        msg="  computational grid size:",
        args=(21, "by", 21, "by", 21),
        exc_info=None,
    )
    kwave_valid = logging.LogRecord(
        name="root",
        level=logging.INFO,
        pathname="/env/site-packages/kwave/kWaveSimulation_helper/expand_grid_matrices.py",
        lineno=10,
        msg="grid %d",
        args=(21,),
        exc_info=None,
    )
    other_bad = logging.LogRecord(
        name="root",
        level=logging.INFO,
        pathname="/env/site-packages/openlifu/sim/kwave_if.py",
        lineno=10,
        msg="unexpected extra arg:",
        args=(123,),
        exc_info=None,
    )

    with kwave_if._sanitize_kwave_logging():  # pylint: disable=protected-access
        assert root_logger.filter(kwave_bad)
        assert root_logger.filter(kwave_valid)
        assert root_logger.filter(other_bad)

    assert root_logger.filters == before_filters
    assert kwave_bad.getMessage() == "  computational grid size: 21 by 21 by 21"
    assert kwave_valid.getMessage() == "grid 21"
    with pytest.raises(TypeError):
        other_bad.getMessage()
