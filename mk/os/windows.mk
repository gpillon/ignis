# Windows hooks (implemented). The contract every mk/os/<os>.mk provides:
#
#   EXE                    executable suffix
#   TARGET_TRIPLE          the cargo target triple
#   KERNEL_BUILD           build the kernel leaf
#   KERNEL_TEST            run the kernel leaf's op tests (GPU)
#   KERNEL_BUILD_INPUTS    extra files whose change makes a CUDA server stale
#   GPU_STATUS             print VRAM use and the processes that may hold it
#   GPU_GUARD              exit non-zero while the GPU is held
#   GPU_PROFILE            run the explicit GPU test profile
#   GPU_RUN                run $IGNIS_MK_GPU_CMD (a sh line) under the GPU lock,
#                          waiting up to $(GPU_LOCK_WAIT) seconds for it
#   GPU_LOCK_SELFTEST      the GPU lock's selftests, on stand-ins
#   SERVER_GUARD           the prerequisite a CUDA start, run and run-ui runs
#                          first (gpu-guard), or none where the hooks below run
#                          the guard themselves once they hold the GPU lock
#   SERVER_START           start $(SERVER_BIN) in the background, wait for ready
#                          (CUDA=1: holding the GPU lock)
#   SERVER_RUN             CUDA=1 `make run`: $(SERVER_BIN) in the foreground,
#                          holding the GPU lock until it exits
#   SERVER_STOP            stop it (FORCE=1: any ignis-server)
#   SERVER_STATUS          report the background server process
#   DEV_UI                 server + Vite as one foreground session; Ctrl+C
#                          (or the session dying) stops both
#   VERSION_TOOL           show / check / set / bump the release version
#                          (mk/version.sh on both hosts -- see below)
#   CHANGELOG_TOOL         draft the release notes for a commit range
#                          (mk/changelog.sh on both hosts -- see below)
#   PYTHON                 the Python 3 that runs mk/*.py (the record indexes)
#   OS_REQUIRED_TOOLS      tools `make doctor` requires
#   OS_OPTIONAL_TOOLS      tools `make doctor` only reports
#   OS_TOOL_HINT           where those tools come from
#   OS_DOCTOR              extra `make doctor` checks (sh, ending in `;`)

# GNU make on Windows falls back to cmd.exe when it finds no sh.exe on PATH;
# every recipe here is POSIX sh.
ifeq ($(findstring sh,$(notdir $(SHELL))),)
  $(error no POSIX sh found (SHELL=$(SHELL)): install Git for Windows and put its usr\bin on PATH)
endif

EXE := .exe
TARGET_TRIPLE ?= x86_64-pc-windows-msvc

# `exec` is load-bearing. GNU make for Windows (the Chocolatey build is 32-bit)
# runs a metacharacter-free command line itself, and a 32-bit parent resolves
# `powershell` to the SysWOW64 copy: a 32-bit PowerShell that cannot see
# System32\nvidia-smi.exe, so every GPU check fails. A shell builtin makes make
# hand the line to sh (64-bit), which starts the real 64-bit PowerShell. Since
# `exec` replaces the shell, a $(PS) hook must be the last command on its line.
PS := exec powershell -NoProfile -ExecutionPolicy Bypass

# One compiler environment for every recipe (GitHub #893). vcvars64.bat's
# VCINSTALLDIR and VSCMD_ARG_TGT_ARCH are in the build fingerprints of the C
# dependencies (onig_sys, esaxx-rs, ring): a cargo run with them and one
# without rebuild each other's. So make imports the MSVC developer environment
# once per tree into MSVC_ENV (mk/windows/msvc-env.ps1; VCVARS names another
# vcvars64.bat) and exports it to every recipe: make build, make test, the GPU
# profile and gpu-run share it, and kernel/build.ps1, finding cl.exe on PATH,
# imports none of its own. A make run by a make inherits it (IGNIS_MSVC_ENV).
# A toolset update removes the directory the import names, and the next make
# imports again; so does deleting MSVC_ENV.
VCVARS ?=
MSVC_ENV := .scratch/msvc-env.mk
MSVC_ENV_END :=
MSVC_ENV_SPACE := $(MSVC_ENV_END) $(MSVC_ENV_END)
ifneq ($(origin IGNIS_MSVC_ENV),environment)
  -include $(MSVC_ENV)
  ifneq ($(MSVC_ENV_TOOLS),)
    ifeq ($(wildcard $(subst $(MSVC_ENV_SPACE),?,$(MSVC_ENV_TOOLS))),)
      $(MSVC_ENV): msvc-env-stale
    endif
  endif
endif
$(MSVC_ENV):
	@$(PS) -File mk/windows/msvc-env.ps1 -Out '$@' $(if $(VCVARS),-Vcvars '$(VCVARS)')
.PHONY: msvc-env-stale
msvc-env-stale: ;

KERNEL_BUILD = $(PS) -File kernel/build.ps1
KERNEL_TEST = $(PS) -File kernel/build.ps1 build -Test
KERNEL_BUILD_INPUTS := $(wildcard kernel/build.ps1)

GPU_STATUS = $(PS) -File mk/windows/gpu.ps1 -Action status
GPU_GUARD = $(PS) -File mk/windows/gpu.ps1 -Action guard -ThresholdMiB $(GPU_THRESHOLD_MIB)
GPU_PROFILE = $(PS) -File scripts/gpu-profile.ps1 -WaitSeconds $(GPU_LOCK_WAIT) $(GPU_PROFILE_ARGS)
GPU_RUN = $(PS) -File mk/windows/gpu.ps1 -Action run -ThresholdMiB $(GPU_THRESHOLD_MIB) -WaitSeconds $(GPU_LOCK_WAIT)
GPU_LOCK_SELFTEST = $(PS) -File mk/windows/gpu-lock-selftest.ps1

# None from make: server.ps1 and devui.ps1 run the guard once they hold the GPU
# lock (IGNIS_MK_GPU_GUARD). The guard's preflight writes and clears the marker
# a GPU profile reads, so run before the lock it could clear the marker of a
# profile that took the lock in between; the profile takes it before its own.
SERVER_GUARD :=
# server.ps1 reads its inputs from the environment: the flag string passes
# through sh and PowerShell untouched that way.
SERVER_CTL_ENV = IGNIS_MK_BIN='$(SERVER_BIN)' IGNIS_MK_ARGS='$(strip $(SERVER_FLAGS))' \
  IGNIS_MK_PID='$(SERVER_PID)' IGNIS_MK_LOG='$(SERVER_LOG)' IGNIS_MK_URL='$(SERVER_URL)' \
  IGNIS_MK_READY_TIMEOUT='$(READY_TIMEOUT)' IGNIS_MK_FORCE='$(FORCE)' IGNIS_MK_GPU_LOCK='$(GPU_LOCKED)' \
  IGNIS_MK_GPU_GUARD='$(GPU_GUARDED)' IGNIS_MK_GPU_THRESHOLD_MIB='$(GPU_THRESHOLD_MIB)'
SERVER_START = $(SERVER_CTL_ENV) $(PS) -File mk/windows/server.ps1 -Action start
SERVER_RUN = $(SERVER_ENV) $(SERVER_CTL_ENV) $(PS) -File mk/windows/server.ps1 -Action run
SERVER_STOP = $(SERVER_CTL_ENV) $(PS) -File mk/windows/server.ps1 -Action stop
SERVER_STATUS = $(SERVER_CTL_ENV) $(PS) -File mk/windows/server.ps1 -Action status
DEV_UI = $(SERVER_CTL_ENV) $(PS) -File mk/windows/devui.ps1

# The two hooks here that are not PowerShell: mk/version.sh is text editing
# over four files and mk/changelog.sh is git and gh, and the sh this file
# already requires (the $(error) above) is Git for Windows', which ships bash.
VERSION_TOOL = bash mk/version.sh
CHANGELOG_TOOL = bash mk/changelog.sh

# The python.org installer puts `python` on PATH; `python3` on Windows is the
# Microsoft Store's stub, which answers by offering to install Python.
PYTHON ?= python

OS_REQUIRED_TOOLS := powershell
OS_OPTIONAL_TOOLS := cmake ninja nvidia-smi
OS_TOOL_HINT := CUDA=1 only: VS 2022 C++ tools, CUDA Toolkit, CMake, Ninja -- README Prerequisites
OS_DOCTOR = echo "cuda:"; \
  cuda="$${CUDA_PATH:-C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1}"; \
  if [ -f "$$cuda/bin/nvcc.exe" ]; then echo "  ok       nvcc ($$cuda)"; \
  else echo "  optional nvcc not under $$cuda (set CUDA_PATH; CUDA=1 only)"; fi;
