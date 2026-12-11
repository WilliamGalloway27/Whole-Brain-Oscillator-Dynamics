"""pytest configuration for project 3: registers the "stochastic" marker, so
pytest knows what it means and does not warn about it."""


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "stochastic: measures a statistic from sampled trajectories; slower, "
        "seeded so still deterministic",
    )
