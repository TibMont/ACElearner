from setuptools import setup, find_packages

PACKAGES = find_packages()

INSTALL_REQUIRES= [
    "matplotlib", 
    "pandas", 
    "openpyxl", 
    "scipy",
    "numpy",
    "networkx"
]

setup(
   name="ACElearner",
   version="0.1",
   description="Active Learning of ACE potentials",
   author="Mirko Fischer",
   author_email="mirko.fischer@uni-muenster.de",
   packages=PACKAGES,
   install_requires=INSTALL_REQUIRES, #external packages as dependencies
)