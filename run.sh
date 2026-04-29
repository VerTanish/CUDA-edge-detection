#!/bin/bash

echo "Building project..."
make

echo "Running project..."
./app images/input images/output

echo "Done."