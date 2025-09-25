from setuptools import setup

setup(
    name="custom_gym",
    version="0.0.1",
    install_requires=["numpy", "pygame", "gymnasium"],
    packages=["custom_gym_package", "custom_gym_package.envs"],
    include_package_data=True,
)