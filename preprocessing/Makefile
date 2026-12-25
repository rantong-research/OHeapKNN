CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic
LDLIBS += -lcrypto
.PHONY: all test clean
all: dealer
dealer: dealer.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@
test: dealer
	python3 -m unittest discover -s tests
clean:
	rm -f dealer
