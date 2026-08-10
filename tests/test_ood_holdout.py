from argparse import Namespace
import json

from scripts.run_ood_holdout import _jobs, _resolved_config
from VIBANN.config import ExperimentConfig


def test_ood_holdout_runner_materializes_all_five_protocols(tmp_path):
    args = Namespace(
        baseline=True,
        families=["Al,Co,Cr,Fe,Ni"],
        base_elements=["Ti"],
        process=["process_route=ST-WQ"],
        temporal_cutoffs=[2020],
        temporal_column="year",
    )
    jobs = _jobs(args)
    assert [override["split_protocol"] for _, override in jobs] == [
        "composition_source",
        "leave_family_out",
        "leave_base_element_out",
        "leave_process_out",
        "temporal",
    ]

    base = ExperimentConfig().to_dict()
    for name, override in jobs:
        path = tmp_path / f"{name}.json"
        resolved = _resolved_config(base, override)
        path.write_text(json.dumps(resolved), encoding="utf-8")
        assert ExperimentConfig.load(path).data.split_protocol == override["split_protocol"]
