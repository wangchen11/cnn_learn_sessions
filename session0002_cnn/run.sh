set -e 
g++ -O2 -fopenmp main.cpp db.cpp -std=c++11 -Wall -o main
./main
