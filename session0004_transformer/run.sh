set -e
g++ -O2 -fopenmp -std=c++11 -Wall main.cpp -o main
./main "$@"
