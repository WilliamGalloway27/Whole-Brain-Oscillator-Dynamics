# Registers the "stochastic" test marker (stands in for pytest.ini, which
# could not be downloaded on Windows). Nothing else happens here.

def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "stochastic: measures a statistic from sampled trajectories; slower, seeded so still deterministic",
    )
