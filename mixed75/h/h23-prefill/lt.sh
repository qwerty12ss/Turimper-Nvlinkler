set -eu
g++ -std=c++17 -O3 -fPIC -shared -I/usr/local/cuda/include src/lt20.cpp -o "$Y/lt20.so" -L/usr/local/cuda/lib64 -lcublasLt
