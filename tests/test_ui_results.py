from pathlib import Path

from vote_simulation.ui.tab_results import _scan_sim_result


def test_scan_sim_result_accepts_hyphenated_model_names(tmp_path: Path) -> None:
    result_dir = tmp_path / "results"
    result_dir.mkdir()
    (result_dir / "DDD_BETA_0-5_v500_c9_i1000.parquet").touch()

    structure = _scan_sim_result(str(tmp_path))

    assert structure == {"DDD_BETA_0-5": {"500": [9]}}
