#!/bin/bash
rm -r build
rm -r dist
rm -r *.egg-info
python3 setup.py sdist bdist_wheel
twine upload dist/*
