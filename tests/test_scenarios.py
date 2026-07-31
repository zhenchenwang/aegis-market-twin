from aegis.core.scenario import ScenarioConfig


def test_scenario_validation_accepts_valid_configuration() -> None:
    scenario = ScenarioConfig(name="test", paths=16, steps=20)
    scenario.validate()


def test_scenario_rejects_invalid_paths() -> None:
    scenario = ScenarioConfig(name="test", paths=0, steps=20)
    try:
        scenario.validate()
    except ValueError as exc:
        assert "paths" in str(exc)
    else:
        raise AssertionError("expected ValueError")
