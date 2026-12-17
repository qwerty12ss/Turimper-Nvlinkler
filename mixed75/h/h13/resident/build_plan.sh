#!/bin/bash
set -eu
cd "$(dirname "$0")"
"${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -shared plan13.cpp -o libplan13.so
