CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++20 -Wall -Wextra -Wno-maybe-uninitialized -Werror

.PHONY: all bench ultralong asan clean

all: bench ultralong

bench:
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude bench/bench_v3.cpp -o build/bench_v3
	./build/bench_v3

ultralong:
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude bench/bench_ultralong.cpp -o build/bench_ultralong
	./build/bench_ultralong

asan:
	@mkdir -p build
	$(CXX) -O1 -g -fsanitize=address,undefined -march=native -std=c++20 -Wall -Wextra -Wno-maybe-uninitialized -Werror -Iinclude bench/bench_v3.cpp -o build/bench_v3_asan
	./build/bench_v3_asan

clean:
	rm -rf build
