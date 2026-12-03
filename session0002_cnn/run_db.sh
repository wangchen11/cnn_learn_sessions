set -e
g++ -std=c++11 main_db.cpp db.cpp -std=c++11 -o main_db
./main_db "$@"
