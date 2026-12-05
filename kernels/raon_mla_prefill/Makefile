# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

include makefiles/common.mk
MODEL_TYPE ?= RAON_1_NANO
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

KERNEL_ARGS :=
IRON_ARGS :=

include makefiles/kernel.mk
include makefiles/bitstream.mk

.PHONY: all kernel link bitstream clean clean_all instructions

all: ${XCLBIN_TARGETS} ${INSTS_TARGETS}

clean_all:
	-@rm -rf build

kernel: ${KERNEL_OBJS}

instructions: ${INSTS_TARGETS}

link: ${IRON_BOTH_MLIR_TARGET}

bitstream: ${XCLBIN_TARGETS}

clean:
	-@rm -rf build/$(MODEL_TYPE)
