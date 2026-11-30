set -e
g++ main_db.cpp db.c -o main_db
./main_db "$@"
