from VIBANN.cli import _parser


def test_cli_exposes_complete_workflow():
    parser = _parser()
    assert parser.parse_args(["inspect-data", "--data", "x.csv"]).command == "inspect-data"
    assert parser.parse_args(["train", "--data", "x.csv", "--output", "out"]).command == "train"
    assert parser.parse_args(["predict", "--data", "x.csv", "--model", "m", "--output", "p.csv"]).command == "predict"
    assert parser.parse_args(
        ["inverse-design", "--data", "x.csv", "--model", "m", "--output", "c.csv"]
    ).command == "inverse-design"
