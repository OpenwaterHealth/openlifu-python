from __future__ import annotations

import sys

import numpy as np
import pytest
import xarray

from openlifu.bf import Pulse, Sequence
from openlifu.geo.point import Point
from openlifu.plan import Protocol
from openlifu.sim import SimSetup, run_simulation
from openlifu.sim.kwave_if import get_settling_time
from openlifu.xdc import Transducer


@pytest.mark.skipif(
    sys.platform == 'darwin',
    reason=(
        "This test is skipped on macOS due to some unresolved known issues with kwave."
        " See https://github.com/OpenwaterHealth/OpenLIFU-python/pull/259#issuecomment-2923230777"
    )
)
def test_run_simulation_runs():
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

    assert isinstance(dataset, xarray.Dataset)
    assert 'p_max' in dataset
    assert 'p_min' in dataset
    assert 'intensity' in dataset


def _small_setup(cycles):
    transducer = Transducer.gen_matrix_array(nx=2, ny=2, pitch=4, kerf=.5, units="mm", sensitivity=1e5)
    sim_setup = SimSetup(x_extent=(-6, 6), y_extent=(-6, 6), z_extent=(-2, 8), spacing=1.0)
    pulse = Pulse(frequency=400e3, duration=cycles / 400e3)
    protocol = Protocol(pulse=pulse, sequence=Sequence(), sim_setup=sim_setup)
    params = protocol.seg_method.ref_params(sim_setup.get_coords())
    delays, apod = protocol.beamform(arr=transducer, target=Point(position=(0, 0, 6)), params=params)
    return transducer, params, delays, apod


@pytest.mark.skipif(sys.platform == 'darwin', reason="kwave known issues on macOS (see test_run_simulation_runs)")
def test_run_simulation_long_pulse_records_steady_state_only():
    """A pulse longer than the settling time is recorded only after the field has settled."""
    transducer, params, delays, apod = _small_setup(cycles=1000)
    ds = run_simulation(arr=transducer, params=params, delays=delays, apod=apod, freq=400e3, cycles=1000,
                        amplitude=1, gpu=False, steady_periods=4)
    assert ds.attrs['steady_state'] == 1
    assert ds.attrs['record_duration_s'] == pytest.approx(4 / 400e3)
    assert ds.attrs['record_start_s'] >= get_settling_time(transducer, params, delays)
    # Settled: recording twice as many periods, later, gives the same field.
    longer = run_simulation(arr=transducer, params=params, delays=delays, apod=apod, freq=400e3, cycles=1000,
                            amplitude=1, gpu=False, steady_periods=8)
    intensity, longer_intensity = ds['intensity'].to_numpy(), longer['intensity'].to_numpy()
    strong = intensity > 0.05 * intensity.max()
    np.testing.assert_allclose(intensity[strong], longer_intensity[strong], rtol=0.01)
    Z = float(params['density'].mean() * params['sound_speed'].mean())
    np.testing.assert_allclose(ds['p_min'].to_numpy(), np.sqrt(2 * 1e4 * intensity * Z), rtol=1e-5)


@pytest.mark.skipif(sys.platform == 'darwin', reason="kwave known issues on macOS (see test_run_simulation_runs)")
def test_run_simulation_short_pulse_records_whole_pulse():
    """A pulse shorter than the settling time is recorded in full; intensity is PII / pulse duration."""
    transducer, params, delays, apod = _small_setup(cycles=2)
    ds = run_simulation(arr=transducer, params=params, delays=delays, apod=apod, freq=400e3, cycles=2,
                        amplitude=1, gpu=False)
    assert ds.attrs['steady_state'] == 0
    assert ds.attrs['record_start_s'] == 0
    assert ds.attrs['record_duration_s'] >= 2 / 400e3 + get_settling_time(transducer, params, delays) - 1e-12
    assert float(ds['intensity'].max()) > 0
