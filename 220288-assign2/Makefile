CC=gcc
CXX=g++

CFLAGS=-O3 -std=c17
CXXFLAGS=-O3 -std=c++17
# Preprocessing flags, not CPP flags
CPPFLAGS=

LIBS=-pthread -lpapi

# First target is the default target
all: problem1 problem2 problem3

BIN=./bin
$(shell mkdir -p $(BIN))

.DEFAULT_TARGET: all
rollno = 220288

# $@ is a variable that contains the target name.
problem1: problem1/$(rollno)-problem1.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $(BIN)/$@.out $(LIBS)

problem2: problem2/$(rollno)-problem2.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $(BIN)/$@.out $(LIBS)

problem3: problem3/$(rollno)-problem3.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $(BIN)/$@.out $(LIBS)

# The target is not a filename, always run the rule even if there is a file
.PHONY: clean
clean:
	rm -rf -- bin *.out compile_commands.json