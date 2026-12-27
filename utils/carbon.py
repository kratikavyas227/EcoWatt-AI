
# Illustrative grid emissions factor.
# Replace with a verified regional factor for real-world use.

GRID_EMISSION_FACTOR = 0.70


def calculate_carbon(grid_energy):
    return grid_energy * GRID_EMISSION_FACTOR


def calculate_solar_savings(solar_energy):
    return solar_energy * GRID_EMISSION_FACTOR
