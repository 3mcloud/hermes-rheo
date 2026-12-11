import pytest

from hermes_rheo.file_readers.trios_rheo_txt import TriosRheoReader


@pytest.mark.parametrize(
    ("filename", "expected_measurements"),
    [
        ("test_aresg2_trios_lims_single_step.txt", 3),
        ("test_aresg2_trios_lims_multiple_step.txt", 8),
    ],
)
def test_trios_lims_export_loads(datadir, filename, expected_measurements):
    """Load TRIOS LIMS exports with the expected steps."""
    data = TriosRheoReader().data_from_filepath(
        str(datadir.join(filename)), create_composite_datasets=False
    )

    assert len(data.measurements) == expected_measurements


ARES_G3_FILE = "test_aresg3_trios_aw_freq_chirp_frequency.txt"
ARES_G2_FILE = "test_aresg2_trios_aw_frequency_compliance.txt"


def test_ares_g3_owchirp_metadata(datadir):
    """ARES-G3 Arbitrary Wave and Frequency Chirp definitions and geometry are read."""
    mset = TriosRheoReader().data_from_filepath(
        str(datadir.join(ARES_G3_FILE)), create_composite_datasets=True
    )
    details = mset.measurements[0].details

    assert details["geometry_name"] == "8.0mm parallel plate,  Stainless steel - G3"
    assert details["geometry_upper_compliance"] == "0.705 mrad/N.m"
    assert details["geometry_lower_compliance"] == "0.705 mrad/N.m"
    assert details["geometry_friction_enabled"] == 1.065
    assert "geometry_friction" not in details

    # Disabled waves 5 and 6 are dropped; the variable A is substituted.
    wave = details["Arbitrary Wave - 1"]
    assert wave["rate (pts/s)"] == 1000
    assert sorted(k for k in wave if k.startswith("wave")) == [f"wave {i}" for i in range(1, 5)]
    assert wave["wave 1"] == {"coef": [0.0], "duration (s)": 1.0, "wave form": "0"}
    assert wave["wave 2"]["coef"][:2] == [0.02, 2.244]
    assert [wave[f"wave {i}"]["duration (s)"] for i in range(2, 5)] == [0.7, 12.6, 0.7]

    chirp = details["Frequency Chirp - 1"]
    assert chirp["chirp_length"] == pytest.approx(10.472)
    assert chirp["waiting_time"] == pytest.approx(2.5)


def test_hr30_friction_is_not_confused_with_friction_flags(datadir):
    """``Friction correction enabled`` / ``calibration date`` lines are not the friction."""
    details = (
        TriosRheoReader()
        .data_from_filepath(
            str(datadir.join("test_hr30_trios_aw_freq_chirp_correlated.txt")),
            create_composite_datasets=True,
        )
        .measurements[0]
        .details
    )
    assert details["geometry_friction"] == "0.278851 µN.m/(rad/s)"
    assert details["geometry_friction_enabled"] == "yes"
    assert details["geometry_name"] == "8.0mm parallel plate, ETC Stainless steel"


def test_arbitrary_wave_definitions_follow_data_step_names(datadir):
    """An AW step numbered after a preceding Frequency step gets its own definition."""
    mset = TriosRheoReader().data_from_filepath(
        str(datadir.join(ARES_G2_FILE)), create_composite_datasets=True
    )
    assert [m.conditions["method"].split("\t")[-1] for m in mset.measurements] == [
        "Frequency - 1",
        "Arbitrary Wave - 2",
    ]
    details = mset.measurements[1].details
    assert [k for k in details if k.startswith("Arbitrary Wave")] == ["Arbitrary Wave - 2"]
    assert details["Arbitrary Wave - 2"]["wave 2"]["coef"][0] == 0.01
