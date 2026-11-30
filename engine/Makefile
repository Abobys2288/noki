# Makefile для нативного движка Ноки-26M.
#
# Linux/Android:
#   make
#   ./slm_chat --model ../export/out/noki-26m.bin
#
# Windows (MinGW-w64, gcc + winpthreads):
#   mingw32-make
#   slm_chat.exe --model ..\export\out\noki-26m.bin
#
# ARMv7:
#   make NEON=1
#
# Тесты:
#   make test_kernels && ./test_kernels
#   make test_tokenizer && ./test_tokenizer ../export/out/noki-26m.bin
#   python tests/make_reference.py --bin ... --out tests/ref.bin
#   make test_parity && ./test_parity --model ... --ref tests/ref.bin

CC ?= gcc
CFLAGS ?= -O3 -std=c99 -Wall -Wextra -Wshadow -Wno-unused-parameter -fno-fast-math
CPPFLAGS ?= -Iinclude -Isrc -D_FILE_OFFSET_BITS=64
LDLIBS ?= -lm -pthread

ifeq ($(OS),Windows_NT)
EXE := .exe
else
EXE :=
endif

ifeq ($(NEON),1)
CFLAGS += -mfpu=neon -mfloat-abi=softfp
endif

CORE_SRCS := \
	src/slm_arena.c \
	src/slm_pool.c \
	src/slm_kernels.c \
	src/slm_tokenizer.c \
	src/slm_loader.c \
	src/slm_forward.c \
	src/slm_sampler.c \
	src/slm_chat.c

CLI_SRCS := $(CORE_SRCS) src/slm_chat_cli.c
SERVER_SRCS := $(CORE_SRCS) src/slm_server.c

.PHONY: all clean test_kernels test_tokenizer test_parity

all: slm_chat$(EXE) slm_server$(EXE)

slm_chat$(EXE): $(CLI_SRCS) include/slm.h include/slm_format.h src/slm_internal.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(CLI_SRCS) $(LDLIBS)

slm_server$(EXE): $(SERVER_SRCS) include/slm.h include/slm_format.h src/slm_internal.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(SERVER_SRCS) $(LDLIBS) -lws2_32

test_kernels$(EXE): $(CORE_SRCS) tests/test_kernels.c src/slm_kernels.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(CORE_SRCS) tests/test_kernels.c $(LDLIBS)

test_tokenizer$(EXE): $(CORE_SRCS) tests/test_tokenizer.c src/slm_tokenizer.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(CORE_SRCS) tests/test_tokenizer.c $(LDLIBS)

test_parity$(EXE): $(CORE_SRCS) tests/test_parity.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(CORE_SRCS) tests/test_parity.c $(LDLIBS)

test_kernels: test_kernels$(EXE)
test_tokenizer: test_tokenizer$(EXE)
test_parity: test_parity$(EXE)

clean:
ifeq ($(OS),Windows_NT)
	-del /Q slm_chat.exe slm_server.exe test_kernels.exe test_tokenizer.exe test_parity.exe 2>NUL
else
	-rm -f slm_chat test_kernels test_tokenizer test_parity
endif
