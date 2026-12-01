set -e
g++ -std=c++11 main_db.cpp db.cpp -o main_db
./main_db "$@"
