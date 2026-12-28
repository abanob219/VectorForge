CXX ?= c++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic
.PHONY: all test demo clean
all: build/vectorforge
build/vectorforge: src/main.cpp include/vectorforge.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude src/main.cpp -o $@
build/test_index: tests/test_index.cpp include/vectorforge.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude tests/test_index.cpp -o $@
test: build/vectorforge build/test_index
	./build/test_index
	python3 -m unittest discover -s tests -v
demo: build/vectorforge
	mkdir -p examples
	./build/vectorforge benchmark --metric cosine --out examples/benchmark_cosine.json
	./build/vectorforge benchmark --metric l2 --out examples/benchmark_l2.json
	./build/vectorforge benchmark --metric cosine --spread 1.0 --noise 2.4 --out examples/benchmark_overlap.json
	python3 tools/report.py examples/benchmark_cosine.json examples/benchmark_l2.json examples/benchmark_overlap.json examples/benchmark_report.html
clean:
	rm -rf build
