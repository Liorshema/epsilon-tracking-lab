from setuptools import find_packages, setup


package_name = "robot_estimation"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        (
            "share/" + package_name,
            ["package.xml"],
        ),
        (
            "share/" + package_name + "/config",
            [
                "config/estimation.yaml",
            ],
        ),
    ],
    install_requires=[
        "setuptools",
        "numpy",
        "scipy",
        "PyYAML",
    ],
    zip_safe=True,
    maintainer="Liorshema",
    maintainer_email="88188484+Liorshema@users.noreply.github.com",
    description=(
        "State estimation package for the Adaptive Target Tracking Testbed."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
    "console_scripts": [
        "estimation_node = robot_estimation.nodes.estimation_node:main",
    ],
},
)