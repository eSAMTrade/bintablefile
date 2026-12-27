from Cython.Build import cythonize
from setuptools import setup, Extension

exts = [Extension(name="bintablefile",
                  sources=["bintablefile/bintablefile.pyx"])]

setup(ext_modules=cythonize(exts, language_level=3))
