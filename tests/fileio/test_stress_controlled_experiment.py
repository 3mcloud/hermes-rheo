from hermes_rheo.file_readers.trios_rheo_txt import TriosRheoReader
from hermes_rheo.transforms.owchirp_analysis import OWChirpAnalysis


def test_stress_controlled_experiment_loads(datadir):
    """Retain the DHR serial number after processing."""
    data = TriosRheoReader().data_from_filepath(
        str(datadir.join("test_dhr30_trios_owchirp.txt")), create_composite_datasets=True
    )

    processed = OWChirpAnalysis()(data)

    assert processed.details["instrument_serial_number"].startswith("5343")


def test_frequency_chirp_band_in_rad_per_s_is_parsed(datadir):
    """HR-30 exports give the chirp band as 'Angular frequency 0.6 rad/s to 60.0 rad/s'."""
    import numpy as np

    data = TriosRheoReader().data_from_filepath(
        str(datadir.join("test_hr30_trios_aw_freq_chirp_correlated.txt")),
        create_composite_datasets=True,
    )
    chirp = data.measurements[1].details["Frequency Chirp - 1"]
    np.testing.assert_allclose(2 * np.pi * chirp["f_lo_hz"], 0.6)
    np.testing.assert_allclose(2 * np.pi * chirp["f_hi_hz"], 60.0)
    np.testing.assert_allclose(chirp["waiting_time"], 2.5)
    np.testing.assert_allclose(chirp["chirp_length"], 26.1799)
