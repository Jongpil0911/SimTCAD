CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -std=c99
ROOT := ../..
INC := -I$(ROOT)/include
LIBDIR := $(ROOT)/target/release

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  RPATH := -Wl,-rpath,$(abspath $(LIBDIR))
  LIBS := -lsimtcad -lm
else
  RPATH := -Wl,-rpath,$(abspath $(LIBDIR))
  LIBS := -lsimtcad -lm -lpthread -ldl
endif

all: diode

diode: diode.c $(ROOT)/include/simtcad.h $(LIBDIR)/libsimtcad.so
	$(CC) $(CFLAGS) $(INC) -o $@ diode.c -L$(LIBDIR) $(RPATH) $(LIBS)

run: diode
	./diode

clean:
	rm -f diode

.PHONY: all run clean
