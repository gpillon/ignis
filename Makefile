# ignis -- developer Makefile.
#
#   make                 the target list (same as `make help`)
#   make dev             build ignis-server, then run it (GPU, release, Playground)
#   make run             run the last build; refuses a missing or stale binary
#   make mock            the same loop on the CPU mock (no GPU, no kernel leaf)
#   make dev-ui          server in the background + Playground with hot reload
#                        (API_KEY=auto: the server generates a key and prints it;
#                        EXPOSE=cloudflare-quick: a public URL, key required)
#   make config          the resolved knobs
#
# Layout
#   Makefile             the platform-neutral target graph (this file)
#   mk/config.mk         the knobs and their defaults (CUDA, PROFILE, UI, ...)
#   mk/os/<os>.mk        the per-OS hooks: target triple, kernel build, GPU
#                        checks, background server control. Windows and
#                        Linux implement every hook.
#   mk/windows/*.ps1     the PowerShell helpers behind the Windows hooks
#   local.mk             untracked per-machine settings (see local.mk.example):
#                        this tree's own, then the main checkout's, which
#                        every worktree of the clone reads
#
# Precedence: command line > environment > local.mk > mk/config.mk.
#
# Recipes run under a POSIX sh: /bin/sh on Linux, Git for Windows' sh.exe on
# Windows (GNU make takes it from PATH). Keep them to plain sh + the tools
# listed by `make doctor`.
#
# There is deliberately no `fmt` target: the repo is not rustfmt-clean and
# diffs stay semantic-only.

MAKEFLAGS += --no-builtin-rules --no-builtin-variables
.SUFFIXES:
.DEFAULT_GOAL := help
# cargo, ninja and vite parallelize internally; make itself stays serial so a
# `run` never races its own freshness check or the GPU guard.
.NOTPARALLEL:

# This tree's own local.mk, then the clone's shared one: the main checkout's,
# found through git's common directory. Their knobs are set with ?=, so the
# first file to set one wins and the environment wins over both.
LOCAL_MK_COMMON := $(shell git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)
LOCAL_MK_SHARED := $(if $(filter %/.git,$(LOCAL_MK_COMMON)),$(LOCAL_MK_COMMON:%/.git=%)/local.mk)
-include local.mk $(filter-out $(abspath local.mk),$(LOCAL_MK_SHARED))
include mk/config.mk

ifeq ($(OS),Windows_NT)
  HOST_OS := windows
else
  HOST_OS := $(shell uname -s | tr '[:upper:]' '[:lower:]')
endif
ifeq ($(wildcard mk/os/$(HOST_OS).mk),)
  $(error unsupported host OS '$(HOST_OS)': add mk/os/$(HOST_OS).mk (start from mk/os/linux.mk))
endif
include mk/os/$(HOST_OS).mk

# ---------------------------------------------------------------------------
# Derived values
# ---------------------------------------------------------------------------

ifeq ($(PROFILE),release)
  PROFILE_DIR := release
else ifeq ($(PROFILE),dev)
  PROFILE_DIR := debug
else
  PROFILE_DIR := $(PROFILE)
endif

ifeq ($(CUDA),1)
  BACKEND := cuda
else
  BACKEND := cpu
endif

# A target that starts a model whose artifact is a path nobody set (local.mk,
# mk/config.mk's MACHINE_PATHS) fails at once, naming the variable, rather
# than after its build.
ARTIFACT_FROM := $(if $(filter flash-next,$(MODEL_FAMILY)),IGNIS_FLASH_NEXT_DIR,$(if $(filter image,$(MODEL_FAMILY)),IGNIS_IMAGE_ARTIFACT,ARTIFACT))
STARTS_A_MODEL := run dev start restart redeploy run-ui dev-ui watch bench-expert-cache
ifneq ($(and $(filter 1,$(CUDA)),$(filter $(STARTS_A_MODEL),$(MAKECMDGOALS)),$(if $(strip $(ARTIFACT)),,none)),)
  $(error $(ARTIFACT_FROM) is not set: MODEL=$(or $(MODEL),27b) takes its artifact from it, a path on this machine. Set it in local.mk (local.mk.example lists it), or ARTIFACT=<path.ninfer> on the command line)
endif

# `--target` is always explicit: .cargo/config.toml pins the MSVC triple for
# Windows, and the flag is what lets the same graph target Linux later.
CARGO_TARGET := --target $(TARGET_TRIPLE)
SERVER_CARGO_FLAGS := -p ignis-server $(CARGO_TARGET) --profile $(PROFILE) $(if $(filter 1,$(CUDA)),--features cuda)
# `cuda`, never `ignis-server/cuda`: cargo reads the latter as a feature of
# ignis-server's dev-dependency on itself, which a build never compiles, so the
# server came out without CUDA and with no error (GitHub #408).
WORKSPACE_FEATURES := $(if $(filter 1,$(CUDA)),--features cuda)
# `make check` also compiles the GPU test no other target builds: the one behind
# ignis-core's test-only `logits-capture` feature (docs/agents/testing.md, Done means).
CHECK_FEATURES := $(WORKSPACE_FEATURES) $(if $(filter 1,$(CUDA)),--features ignis-core/logits-capture)

BIN_DIR := $(CARGO_TARGET_DIR)/$(TARGET_TRIPLE)/$(PROFILE_DIR)
SERVER_BIN := $(BIN_DIR)/ignis-server$(EXE)
# Records the backend of the last `make build`, so `make run CUDA=1` cannot
# silently start a binary that was built as the CPU mock (or the reverse).
SERVER_STAMP := $(BIN_DIR)/ignis-server.backend
BUILT_BACKEND = $(strip $(if $(wildcard $(SERVER_STAMP)),$(file < $(SERVER_STAMP))))

SERVER_URL := http://$(BIND)
# The server's own default when METRICS_BIND is empty (DEFAULT_METRICS_BIND).
METRICS_URL := http://$(or $(METRICS_BIND),127.0.0.1:9464)
# KV-disk as a start will get it (spec vram-budget/03): the budget the server
# takes, and the directory its per-process directories go in, resolved the
# way --kv-disk-path is.
KV_DISK_BUDGET = $(or $(KV_DISK_BYTES),$(if $(filter flash-next qwen4,$(MODEL_FAMILY)),4G,0))
KV_DISK_LOCATION = $(strip $(if $(filter auto,$(KV_DISK_PATH)),$(if $(filter windows,$(HOST_OS)),$(subst \,/,$(LOCALAPPDATA))/ignis/cache/kv-disk,$(or $(XDG_CACHE_HOME),$(HOME)/.cache)/ignis/kv-disk),$(if $(filter-out model,$(KV_DISK_PATH)),$(KV_DISK_PATH),$(or $(patsubst %/,%,$(dir $(ARTIFACT))),<the artifact's directory>))))
SERVER_PID := $(RUNTIME_DIR)/ignis-server.pid
SERVER_LOG := $(RUNTIME_DIR)/ignis-server.log
# LANES goes to the started model's own section (GitHub #336): both models take
# the decode lanes, so a general value would follow a switch to the other one
# -- Flash-Next's 3 becoming the 27B's.
LANES_SCOPE = $(if $(filter flash-next,$(MODEL_FAMILY)),qwen38flashnext,$(if $(filter qwen4,$(MODEL_FAMILY)),qwen435ba3b,qwen38))

GPU_ENGINE_FLAGS = $(if $(ARTIFACT),--model-artifact $(ARTIFACT)) \
  $(if $(KV_FORMAT),--model-kv-format $(KV_FORMAT)) \
  $(if $(MAX_CONTEXT),--model-max-context $(MAX_CONTEXT)) \
  $(if $(PREFILL_CHUNK),--model-prefill-chunk $(PREFILL_CHUNK))   $(if $(PREFILL_CHUNK_SOLO),--model-prefill-chunk-solo $(PREFILL_CHUNK_SOLO))   $(if $(DECODE_SHARE),--model-decode-share $(DECODE_SHARE))   $(if $(LANES),--$(LANES_SCOPE)-spec-decode-lanes $(LANES)) \
  $(if $(KV_POOL_BYTES),--vram-kv-pool-bytes $(KV_POOL_BYTES))   $(if $(VRAM_HEADROOM),--vram-headroom-bytes $(VRAM_HEADROOM))   $(if $(VRAM_BUDGET),--vram-budget-bytes $(VRAM_BUDGET))   $(if $(filter 1,$(ALLOW_VRAM_OVERSUBSCRIPTION)),--vram-allow-oversubscription) \
  $(if $(filter 1,$(ALLOW_EXPERT_CACHE_BELOW_FLOOR)),--vram-allow-expert-cache-below-floor)   $(if $(filter 0,$(ALLOW_EXPERT_CACHE_BELOW_FLOOR)),--vram-allow-expert-cache-below-floor false) \
  $(if $(PINNED_EXPERT_BYTES),--vram-pinned-expert-bytes $(PINNED_EXPERT_BYTES)) \
  $(if $(KV_HOST_POOL_BYTES),--reuse-kv-host-pool-bytes $(KV_HOST_POOL_BYTES))   $(if $(NGRAM_HOT_BYTES),--ngram-hot-bytes $(NGRAM_HOT_BYTES)) \
  $(if $(IMAGE_27B_KV_HOST_POOL_BYTES),--qwen38-reuse-kv-host-pool-bytes $(IMAGE_27B_KV_HOST_POOL_BYTES))   $(if $(FN_KV_HOST_POOL_BYTES),--qwen38flashnext-reuse-kv-host-pool-bytes $(FN_KV_HOST_POOL_BYTES))   $(if $(HOST_MARGIN_BYTES),--model-host-margin-bytes $(HOST_MARGIN_BYTES)) \
  $(if $(KV_DISK_BYTES),--kv-disk-bytes $(KV_DISK_BYTES))   $(if $(KV_DISK_PATH),--kv-disk-path $(KV_DISK_PATH)) \
  $(if $(RETAINED_DEVICE),--reuse-retained-device $(RETAINED_DEVICE)) \
  $(if $(RETAINED_HOST),--reuse-retained-host $(RETAINED_HOST)) \
  $(if $(filter-out image,$(MODEL_FAMILY)),$(if $(filter 1,$(VISION)),--vision-enabled,$(if $(filter 0,$(VISION)),--vision-enabled false)) $(if $(VISION_MAX_TOKENS),--vision-max-tokens $(VISION_MAX_TOKENS))) \
  $(if $(ROPE_SCALING),--model-rope-scaling $(ROPE_SCALING)) \
  $(if $(REQUEST_TIMEOUT),--server-request-timeout $(REQUEST_TIMEOUT))   $(if $(STREAM_TIMEOUT),--server-stream-timeout $(STREAM_TIMEOUT)) \
  $(if $(SPEC),--spec-backend $(SPEC) $(if $(filter-out off,$(SPEC)),$(if $(DRAFT_TOKENS),--spec-draft-tokens $(DRAFT_TOKENS)) $(if $(DRAFT_HEAD),--spec-draft-head $(DRAFT_HEAD))))   $(if $(DRAFT_ROWS),--spec-draft-rows $(DRAFT_ROWS))
SERVER_FLAGS = --server-bind $(BIND) \
  $(if $(filter 1,$(CUDA)),$(GPU_ENGINE_FLAGS)) \
  $(if $(SERVED_MODEL),--model-id $(SERVED_MODEL)) \
  $(if $(filter 1,$(UI)),--server-ui,--server-ui false) \
  $(if $(filter 0,$(METRICS)),--server-metrics false,$(if $(METRICS_BIND),--server-metrics-bind $(METRICS_BIND))) \
  $(if $(API_KEY),--server-api-key $(API_KEY)) \
  $(if $(EXPOSE),--server-expose $(EXPOSE)) \
  $(if $(SYSTEM_MESSAGE_POLICY),--server-system-message-policy $(SYSTEM_MESSAGE_POLICY)) \
  $(if $(DEVELOPER_MESSAGE_POLICY),--server-developer-message-policy $(DEVELOPER_MESSAGE_POLICY)) \
  $(if $(DEFAULT_MAX_TOKENS),--model-default-max-tokens $(DEFAULT_MAX_TOKENS)) \
  $(if $(IDLE_UNLOAD),--model-idle-unload $(IDLE_UNLOAD)) \
  $(if $(LOOP_GUARD),--model-loop-guard $(LOOP_GUARD)) \
  $(ARGS)
# The KV pool `make config` reports (ADR 0045). The 27B is resident: its pool
# takes the rest of the VRAM budget. Flash-Next on a card that cannot hold
# every expert is offloaded: 524,288 tokens, capped at every lane's context and
# never below one context plus a page per retained slot. Sh arithmetic,
# evaluated in the recipe; the server's plan (ignis.runtime.flash_next_plan) is
# the authority, and a card that holds every expert gets the rest instead.
COMMA := ,
FN_CONTEXT_TOKENS = ((($(or $(MAX_CONTEXT),40960)+63)/64*64))
FN_LANE_TOKENS = ($(or $(LANES),3)*$(FN_CONTEXT_TOKENS))
FN_DEFAULT_TOKENS = ($(FN_LANE_TOKENS)<524288?$(FN_LANE_TOKENS):524288)
FN_FLOOR_TOKENS = ($(FN_CONTEXT_TOKENS)+64*($(or $(RETAINED_HOST),8)+$(or $(RETAINED_DEVICE),0)))
KV_POOL_PLAN = $(if $(KV_POOL_BYTES),$(if $(filter flash-next,$(MODEL_FAMILY)),offloaded,resident) $(KV_POOL_BYTES) (named$(COMMA) $$(sh mk/kv-pool-tokens.sh '$(KV_POOL_BYTES)' $(MODEL_FAMILY) $(or $(KV_FORMAT),hq-e8-2b)) tokens),$(if $(filter flash-next,$(MODEL_FAMILY)),offloaded $$(( $(FN_DEFAULT_TOKENS)>$(FN_FLOOR_TOKENS)?$(FN_DEFAULT_TOKENS):$(FN_FLOOR_TOKENS) )) tokens,resident (the rest of the VRAM budget)))
SERVER_ENV = $(if $(LOG_LEVEL),IGNIS_LOG_LEVEL=$(LOG_LEVEL)) $(if $(LOG_FORMAT),IGNIS_LOG_FORMAT=$(LOG_FORMAT))
# The served id: Flash-Next's own, the image model's own, the id MODEL names (mk/config.mk), the
# abliterated variant's catalog id with UNCENSORED=1 (ADR 0047: one family, two
# artifacts, told apart by the served id), or none for the 27B (the server's
# default).
SERVED_MODEL := $(if $(filter flash-next,$(MODEL_FAMILY)),qwen3.8-flash-next,$(if $(filter image,$(MODEL_FAMILY)),ignis-image-2.1-turbo,$(or $(filter-out 27b,$(MODEL)),$(if $(filter 1,$(UNCENSORED)),qwen3.8-27b-abliterated))))
SMOKE_MODEL := $(or $(SERVED_MODEL),qwen3.8-27b)
# A generated key (API_KEY=auto) is unknown to make: pass the printed one.
SMOKE_AUTH := $(if $(filter-out auto,$(API_KEY)),-H 'Authorization: Bearer $(API_KEY)')

GPU_GUARDED := $(and $(filter 1,$(CUDA)),$(filter 1,$(GPU_CHECK)))
# A CUDA server, and make watch's cargo-watch, holds the GPU lock (GitHub #707);
# GPU_CHECK=0 skips the guard, never the lock.
GPU_LOCKED := $(filter 1,$(CUDA))

# $(call rfiles,<dir>): every file below <dir>, recursively (directories are
# descended, never listed: `<entry>/.` only exists for a directory).
rfiles = $(foreach e,$(wildcard $(1:=/*)),$(if $(wildcard $e/.),$(call rfiles,$e),$e))

# What the server binary is made of. Test trees are left out: they never
# reach the binary. web/dist is embedded by crates/server/build.rs. The
# kernel sources mirror the whitelist in crates/artifact/build.rs and only
# count for a CUDA build.
SERVER_CRATES := server core runtime artifact logging
SERVER_INPUTS := Cargo.toml $(wildcard .cargo/config.toml) \
  $(foreach c,$(SERVER_CRATES),crates/$c/Cargo.toml $(wildcard crates/$c/build.rs) $(call rfiles,crates/$c/src)) \
  $(call rfiles,web/dist)
ifeq ($(CUDA),1)
  SERVER_INPUTS += $(wildcard kernel/CMakeLists.txt) $(KERNEL_BUILD_INPUTS) \
    $(foreach r,src include vendor/src vendor/include,$(call rfiles,kernel/$r))
endif

WEB_INDEX := web/dist/index.html
WEB_DEPS := web/node_modules/.package-lock.json
WEB_INPUTS := $(call rfiles,web/src) \
  $(wildcard web/index.html web/package.json web/vite.config.ts web/tsconfig.json web/mock.ts)

# $(call stale_error,<what>,<file>,<newer inputs>,<fix>)
define stale_error
if [ -e "$2" ]; then \
  echo "error: $1 is out of date ($2)"; \
  echo "  changed since it was built:"; \
  for f in $(wordlist 1,8,$3); do echo "    $$f"; done; \
  $(if $(word 9,$3),echo "    ... and $(words $(wordlist 9,999999,$3)) more";) \
else \
  echo "error: $1 is not built ($2)"; \
fi; \
echo "  fix: $4"; \
exit 1
endef

# ---------------------------------------------------------------------------
##@ Help
# ---------------------------------------------------------------------------

.PHONY: help
help: ## Show this list
	@awk 'BEGIN { FS = ":.*## " } \
	  /^##@/ { printf "\n%s\n", substr($$0, 5); next } \
	  /^[a-zA-Z0-9_.%-]+:.*## / { printf "  %-16s %s\n", $$1, $$2 }' Makefile
	@echo ""
	@echo "Knobs (make config for all):  CUDA=$(CUDA)  PROFILE=$(PROFILE)  UI=$(UI)  METRICS=$(METRICS)  BIND=$(BIND)  host=$(HOST_OS)"
	@echo "GPU engine: MAX_CONTEXT=$(or $(MAX_CONTEXT),the profile's)  SPEC=$(or $(SPEC),server default)  DRAFT_TOKENS=$(or $(DRAFT_TOKENS),the profile's)  KV_FORMAT=$(KV_FORMAT)"
	@echo "  e.g.  make dev CUDA=0 PROFILE=dev      make dev-ui SPEC=off MAX_CONTEXT=40960"

.PHONY: config
config: ## Print the resolved knobs and paths
	@echo "host OS         $(HOST_OS)"
	@echo "target triple   $(TARGET_TRIPLE)"
	@echo "CUDA            $(CUDA)  (backend=$(BACKEND))"
	@echo "PROFILE         $(PROFILE)  (dir=$(PROFILE_DIR))"
	@echo "UI              $(UI)"
	@echo "METRICS         $(METRICS)  $(if $(filter 0,$(METRICS)),(off),(Prometheus: $(METRICS_URL)/metrics; Playground: /ui/metrics$(if $(or $(API_KEY),$(EXPOSE)), behind the API key)))"
	@echo "ARTIFACT        $(ARTIFACT)"
	@echo "UNCENSORED      $(if $(filter 1,$(UNCENSORED)),1  (default ARTIFACT is the huihui-abliterated image, served as qwen3.8-27b-abliterated),off)"
	@echo "engine (CUDA=1) context=$(or $(MAX_CONTEXT),default) kv=$(or $(KV_FORMAT),default) chunk=$(or $(PREFILL_CHUNK),$(if $(filter image,$(MODEL_FAMILY)),default,server default (auto, the card class's profile: 2048 on the 5090 and the 96 GB card))) chunk_solo=$(or $(PREFILL_CHUNK_SOLO),$(if $(filter image,$(MODEL_FAMILY)),default,$(if $(filter flash-next,$(MODEL_FAMILY)),server default (auto: the chunk),server default (the chunk: pinned by the 16 and 24 GB profiles, auto's on the 5090; auto runs its ladder on an RTX 30 or 40 card no profile pins)))) pool=$(KV_POOL_PLAN) host_pool=$(or $(KV_HOST_POOL_BYTES),default) (flash-next $(or $(FN_KV_HOST_POOL_BYTES),default)) timeout=$(or $(REQUEST_TIMEOUT),default) stream_timeout=$(or $(STREAM_TIMEOUT),default) spec=$(or $(SPEC),$(if $(filter qwen4,$(MODEL_FAMILY)),the profile's (MTP at 2 drafts on the RTX 5090 and on 16 GB cards; off elsewhere),$(if $(filter flash-next,$(MODEL_FAMILY)),off (SPEC=mtp turns the MTP head on),server default (auto, the card class's profile: dflash2))))$(if $(filter-out off,$(SPEC)),/$(or $(DRAFT_TOKENS),the profile's window)$(if $(DRAFT_HEAD),/$(DRAFT_HEAD)))$(if $(DRAFT_ROWS), rows=$(DRAFT_ROWS)) rope=$(or $(ROPE_SCALING),auto)"
	@echo "PLAN            $(if $(filter image,$(MODEL_FAMILY)),(image model: no context, lanes, prefill chunk, speculation, KV pool or vision; the server plans its own VRAM),$(if $(filter flash-next,$(MODEL_FAMILY)),lanes=$(LANES) context/lane=$(or $(MAX_CONTEXT),default) kv=$(or $(KV_FORMAT),default) prefill_chunk=$(or $(PREFILL_CHUNK),default) decode_share=$(if $(DECODE_SHARE),$(DECODE_SHARE)%,25% (default)) retained_host=$(or $(RETAINED_HOST),8 (Flash-Next default)) kv_ram_arena=$(or $(FN_KV_HOST_POOL_BYTES),default) host_margin=$(or $(HOST_MARGIN_BYTES),4G (default)) kv_pool=$(KV_POOL_PLAN) expert_cache_floor=$(if $(filter 0,$(ALLOW_EXPERT_CACHE_BELOW_FLOOR)),12G (refused below),12G (below it allowed with a warning)) ngram_hot=$(or $(NGRAM_HOT_BYTES),1G (default; auto = what the host plan leaves)),(Flash-Next only: the plan is the server's for every other model)))"
	@echo "KV-DISK (CUDA=1) $(if $(filter 0,$(KV_DISK_BUDGET)),off$(if $(KV_DISK_BYTES),, (the 27B's default; KV_DISK_BYTES=4G turns it on)),budget=$(KV_DISK_BUDGET) (cut at start to the volume's free space less 10 GiB) dir=$(KV_DISK_LOCATION)/ignis-kv-disk/<pid>-<nonce>)"
	@echo "VISION (CUDA=1) $(if $(filter image,$(MODEL_FAMILY)),(image model: no vision flag is passed),$(if $(filter 1,$(VISION)),on ,$(if $(filter 0,$(VISION)),off  (image parts are refused with vision_disabled),the profile's  (every built-in profile turns it on for the 27B and leaves it off on Flash-Next, rtx5090 on for Qwen4-35B-A3B too; VISION=1 or VISION=0 decides))) max_tokens=$(or $(VISION_MAX_TOKENS),(server default)))"
	@echo "VRAM (CUDA=1)   $(if $(VRAM_BUDGET),budget=$(VRAM_BUDGET)$(if $(filter 1,$(ALLOW_VRAM_OVERSUBSCRIPTION)), (oversubscription allowed)),headroom=$(or $(VRAM_HEADROOM),(server default: 1536M))) retained_device=$(or $(RETAINED_DEVICE),(server default: 0)) retained_host=$(or $(RETAINED_HOST),(server default: two per lane))"
	@echo "MODEL           $(MODEL_FAMILY)  $(if $(filter image,$(MODEL_FAMILY)),(the image model served as $(SERVED_MODEL); generation and edit routes, no text engine knobs),$(if $(filter flash-next,$(MODEL_FAMILY)),(Qwen3.8-Flash-Next as $(SERVED_MODEL); lanes=$(LANES); its prefetch width 16, 10 in prefill is not a server flag yet),$(if $(filter qwen4,$(MODEL_FAMILY)),(Qwen4-35B-A3B as $(SERVED_MODEL) from $(or $(ARTIFACT),the artifact ARTIFACT=<path> names)),$(if $(SERVED_MODEL),(Qwen3.8-27B served as $(SERVED_MODEL)),(Qwen3.8-27B under the server's default id)))$(if $(LANES), lanes=$(LANES))))"
	@echo "BIND            $(BIND)"
	@echo "LOG_LEVEL       $(or $(LOG_LEVEL),(server default))"
	@echo "LOG_FORMAT      $(or $(LOG_FORMAT),(server default))"
	@echo "API_KEY         $(if $(API_KEY),$(if $(filter auto,$(API_KEY)),auto (generated and printed at start),set),$(if $(EXPOSE),(none: auto, required by EXPOSE),(none: /v1 is open)))"
	@echo "EXPOSE          $(or $(EXPOSE),(none: reachable at BIND only))"
	@echo "MAX_TOKENS      default=$(or $(DEFAULT_MAX_TOKENS),(server default: 38912)) (a request that sends no max_tokens; 0 = up to the context)"
	@echo "IDLE_UNLOAD     $(or $(IDLE_UNLOAD),(server default: 300)) (seconds unused before the model is unloaded; 0 = never)"
	@echo "LOOP_GUARD      $(or $(LOOP_GUARD),(server default: rewind)) (rewind, log or off; a bench or a gate passes off, except the gate's loop-rate leg)"
	@echo "MESSAGES        system=$(or $(SYSTEM_MESSAGE_POLICY),(server default: merge)) developer=$(or $(DEVELOPER_MESSAGE_POLICY),(server default: inplace))"
	@echo "ARGS            $(ARGS)"
	@echo "GPU_CHECK       $(GPU_CHECK)  (threshold $(GPU_THRESHOLD_MIB) MiB; a GPU test or gpu-run waits up to GPU_LOCK_WAIT=$(GPU_LOCK_WAIT)s for the GPU lock)"
	@echo "server binary   $(SERVER_BIN)"
	@echo "built backend   $(or $(BUILT_BACKEND),(unknown: not built by make))"
	@echo "server flags    $(strip $(SERVER_FLAGS))"
	@echo "runtime dir     $(RUNTIME_DIR)"

print-%: ## Print one make variable (make print-SERVER_BIN)
	@echo '$*=$($*)'

# ---------------------------------------------------------------------------
##@ Setup
# ---------------------------------------------------------------------------

.PHONY: doctor
doctor: ## Check the toolchain, the artifact and the web deps
	@missing=0; \
	check() { \
	  if command -v "$$1" >/dev/null 2>&1; then printf '  ok       %s\n' "$$1"; \
	  elif [ "$$2" = optional ]; then printf '  optional %s (%s)\n' "$$1" "$$3"; \
	  else printf '  MISSING  %s (%s)\n' "$$1" "$$3"; missing=1; fi; \
	}; \
	echo "tools:"; \
	check $(CARGO) required "https://rustup.rs"; \
	check rustup required "https://rustup.rs"; \
	check $(NPM) required "Node.js, for the Playground"; \
	check curl required "smoke / status checks"; \
	$(foreach t,$(OS_REQUIRED_TOOLS),check $(t) required "$(OS_TOOL_HINT)";) \
	$(foreach t,$(OS_OPTIONAL_TOOLS),check $(t) optional "$(OS_TOOL_HINT)";) \
	if $(CARGO) watch --version >/dev/null 2>&1; then echo "  ok       cargo-watch"; \
	else echo "  optional cargo-watch (make watch: cargo install cargo-watch)"; fi; \
	echo "rust target:"; \
	if rustup target list --installed 2>/dev/null | grep -qx "$(TARGET_TRIPLE)"; then echo "  ok       $(TARGET_TRIPLE)"; \
	else echo "  MISSING  $(TARGET_TRIPLE) (make setup)"; missing=1; fi; \
	echo "artifact:"; \
	if [ -f "$(ARTIFACT)" ]; then echo "  ok       $(ARTIFACT)"; \
	else echo "  missing  $(ARTIFACT) (only needed with CUDA=1)"; fi; \
	echo "web:"; \
	if [ -f "$(WEB_DEPS)" ]; then echo "  ok       web/node_modules"; \
	else echo "  missing  web/node_modules (make web-install)"; fi; \
	if [ -f "$(WEB_INDEX)" ]; then echo "  ok       web/dist"; \
	else echo "  missing  web/dist (make web-build; UI=1 builds do it for you)"; fi; \
	$(OS_DOCTOR) \
	exit $$missing

.PHONY: setup
setup: web-install ## Install the Rust target and the web dependencies, and turn on the commit-message hook
	rustup target add $(TARGET_TRIPLE)
	git config core.hooksPath .githooks

# ---------------------------------------------------------------------------
##@ Build
# ---------------------------------------------------------------------------

.PHONY: build
build: $(if $(filter 1,$(UI)),web-build) ## Build ignis-server (CUDA=1 builds the kernel leaf too)
	$(CARGO) build $(SERVER_CARGO_FLAGS)
	@printf '%s\n' "$(BACKEND)" > "$(SERVER_STAMP)"
	@echo "built $(SERVER_BIN)  (backend=$(BACKEND), profile=$(PROFILE), ui=$(if $(wildcard $(WEB_INDEX)),embedded,absent))"

.PHONY: build-all
build-all: ## Build every workspace binary (server, bench, inspect, vendor)
	$(CARGO) build --workspace $(CARGO_TARGET) --profile $(PROFILE) $(WORKSPACE_FEATURES)

.PHONY: kernel
kernel: ## Build the C++/CUDA kernel leaf only
	$(KERNEL_BUILD)

.PHONY: release
release: ## Clean-slate release build: web + GPU server
	$(MAKE) --no-print-directory web-build
	$(MAKE) --no-print-directory build PROFILE=release CUDA=1 UI=1

# ---------------------------------------------------------------------------
##@ Run
# ---------------------------------------------------------------------------

# CUDA=1: the server takes the GPU lock before it starts and holds it until
# it exits (SERVER_RUN, GitHub #707); a lock someone else holds refuses it.
# SERVER_GUARD is the GPU guard a CUDA start runs first, where the OS's server
# hooks do not run it themselves under the lock (mk/os/windows.mk says why).
.PHONY: run
run: _require-built $(SERVER_GUARD) ## Run the last build in the foreground (never builds)
	$(if $(GPU_LOCKED),$(SERVER_RUN),$(SERVER_ENV) $(SERVER_BIN) $(SERVER_FLAGS))

.PHONY: dev
dev: ## Build, then run in the foreground (stops at a build error)
	$(MAKE) --no-print-directory build
	$(MAKE) --no-print-directory run

.PHONY: mock
mock: ## `make dev` on the CPU mock: no GPU, no kernel leaf, no artifact
	$(MAKE) --no-print-directory dev CUDA=0

.PHONY: start
start: _require-built $(SERVER_GUARD) ## Daemon: start in the background, outlives the terminal until make stop
	@mkdir -p "$(RUNTIME_DIR)"
	@$(SERVER_ENV) $(SERVER_START)

.PHONY: stop
stop: ## Stop the background server (FORCE=1 also stops one make did not start)
	@$(SERVER_STOP)

.PHONY: restart
restart: ## Stop, then start the last build again (no build)
	$(MAKE) --no-print-directory stop
	$(MAKE) --no-print-directory start

.PHONY: redeploy
redeploy: ## Build, and only if it succeeds: stop + start
	$(MAKE) --no-print-directory build
	$(MAKE) --no-print-directory stop
	$(MAKE) --no-print-directory start

.PHONY: status
status: ## Is the server up? (process, pid file, /v1/models)
	-@$(SERVER_STATUS)
	@code=$$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "$(SERVER_URL)/v1/models" 2>/dev/null); \
	case "$$code" in \
	  200) echo "http: $(SERVER_URL) is serving";; \
	  401) echo "http: $(SERVER_URL) is serving (API key required)";; 	  503) echo "http: $(SERVER_URL) is loading or warming up (503 server_not_ready, GitHub #129, #329)";; \
	  *) echo "http: nothing answering on $(SERVER_URL)";; \
	esac

.PHONY: logs
logs: ## Follow the background server log
	@[ -f "$(SERVER_LOG)" ] || { echo "no log at $(SERVER_LOG) (make start writes it)"; exit 1; }
	tail -n 100 -f "$(SERVER_LOG)"

.PHONY: smoke
smoke: ## One /v1/models + one short chat completion (MODEL=image: one 1024x1024 image) against BIND
	curl -fsS $(SMOKE_AUTH) "$(SERVER_URL)/v1/models"
	@echo ""
ifeq ($(MODEL_FAMILY),image)
	curl -fsS $(SMOKE_AUTH) "$(SERVER_URL)/v1/images/generations" -H 'Content-Type: application/json' \
	  -d '{"model":"$(SMOKE_MODEL)","prompt":"a red circle on white","size":"1024x1024","n":1,"seed":1}' \
	  -o /dev/null -w 'one 1024x1024 image: HTTP %{http_code}, %{size_download} bytes\n'
else
	curl -fsS $(SMOKE_AUTH) "$(SERVER_URL)/v1/chat/completions" -H 'Content-Type: application/json' \
	  -d '{"model":"$(SMOKE_MODEL)","messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'
	@echo ""
endif

.PHONY: metrics
metrics: ## Scrape the metrics listener (on by default; METRICS=0 starts a server without it; no key)
	curl -fsS "$(METRICS_URL)/metrics"

.PHONY: canary
canary: ## ignis-bench canary suite against the running server
	$(CARGO) run -p ignis-bench $(CARGO_TARGET) -- canary --endpoint $(SERVER_URL)

# Freshness guard for run/start: fails with the reason instead of building.
# The sub-make's own "*** Error" trailer is dropped; the reason is on stdout.
.PHONY: _require-built
_require-built:
	@$(MAKE) --no-print-directory STRICT=1 _fresh 2>/dev/null || { echo "(run/start never build: see the fix above)"; exit 1; }

.PHONY: _fresh
_fresh: $(SERVER_BIN) $(if $(filter 1,$(UI)),$(if $(wildcard $(WEB_INDEX)),$(WEB_INDEX))) $(if $(filter 1,$(CUDA)),_require-artifact)
	@built='$(BUILT_BACKEND)'; \
	if [ -z "$$built" ]; then \
	  echo "warning: $(SERVER_BIN) was not built by make; cannot confirm it is the $(BACKEND) backend"; \
	elif [ "$$built" != "$(BACKEND)" ]; then \
	  echo "error: $(SERVER_BIN) was built with backend=$$built, but CUDA=$(CUDA) wants $(BACKEND)"; \
	  echo "  fix: make build CUDA=$(CUDA)   (or make dev)"; \
	  exit 1; \
	fi

$(SERVER_BIN): $(SERVER_INPUTS)
	@$(call stale_error,ignis-server,$@,$?,make build   (or make dev to build and run))

.PHONY: _require-artifact
_require-artifact:
	@[ -f "$(ARTIFACT)" ] || { echo "error: artifact not found: $(ARTIFACT)"; echo "  fix: ARTIFACT=<path.ninfer>, or CUDA=0 for the CPU mock"; $(if $(filter 1,$(UNCENSORED)),echo "  fetch: ignis-server model download qwen3.8-27b-abliterated --download-path $(patsubst %/,%,$(dir $(ARTIFACT)))";) exit 1; }

# ---------------------------------------------------------------------------
##@ Web (Playground)
# ---------------------------------------------------------------------------

.PHONY: web-install
web-install: $(WEB_DEPS) ## npm ci, only when package-lock.json changed

.PHONY: web-build
web-build: $(WEB_INDEX) ## Build web/dist, only when web sources changed

# Vite runs as `node vite.js`, never through npm: on Windows make may start
# npm.cmd, and a batch file answers Ctrl+C with "Terminate batch job (Y/N)?"
# instead of exiting.
# $(call vite,<env assignments>,<vite args>)
vite = cd web && $1 exec node node_modules/vite/bin/vite.js $2

# The Swagger UI the API reference serves (ADR 0036) is vendored under
# crates/server/assets, but its *version* lives where every other frontend
# dependency's does: web/package.json. Bump it there, run
# `make swagger-ui-sync`, commit the copied files. `swagger-ui-check`
# (mk/swagger-ui-check.sh, which the release workflow's test job runs) fails
# when the two disagree, so a bump cannot be forgotten half-done. The script
# holds the list of vendored files; the sync reads it from `--files`.
SWAGGER_SRC := web/node_modules/swagger-ui-dist
SWAGGER_DST := crates/server/assets/swagger-ui

.PHONY: swagger-ui-sync
swagger-ui-sync: $(WEB_DEPS) ## Re-vendor Swagger UI from web/node_modules (after bumping it in web/package.json)
	@v=$$(node -p "require('./$(SWAGGER_SRC)/package.json').version"); 	for f in $$(bash mk/swagger-ui-check.sh --files); do cp "$(SWAGGER_SRC)/$$f" "$(SWAGGER_DST)/$$f" || exit 1; done; 	sed -i "s/^\`swagger-ui-dist\` \*\*.*\*\*, from npm/\`swagger-ui-dist\` **$$v**, from npm/" "$(SWAGGER_DST)/IGNIS-VENDOR.md"; 	echo "vendored swagger-ui-dist $$v -- commit $(SWAGGER_DST) and rebuild the server"

.PHONY: swagger-ui-check
swagger-ui-check: $(WEB_DEPS) ## Fail when the vendored Swagger UI is not the version web/package.json pins
	@bash mk/swagger-ui-check.sh

.PHONY: web-dev
web-dev: $(WEB_DEPS) ## Vite with hot reload, proxying /v1 to the server on BIND
	$(call vite,IGNIS_URL=$(SERVER_URL))

.PHONY: web-mock
web-mock: $(WEB_DEPS) ## Vite with hot reload against the in-process fake engine
	$(call vite,,--mode mock)

.PHONY: dev-ui
dev-ui: ## Build, then run-ui (Ctrl+C stops the server and Vite together)
	$(MAKE) --no-print-directory build
	$(MAKE) --no-print-directory run-ui

.PHONY: run-ui
run-ui: _require-built $(SERVER_GUARD) $(WEB_DEPS) ## Last build + Vite hot reload as one session; Ctrl+C stops both
	@mkdir -p "$(RUNTIME_DIR)"
	@$(SERVER_ENV) $(DEV_UI)

# CUDA=1: cargo-watch runs as gpu-run's command, under the GPU lock for as
# long as it runs, refused at once as make start is (GPU_LOCK_WAIT=0), the
# guard run once the lock is held (GPU_CHECK=0 skips it, not the lock).
WATCH_CMD = $(SERVER_ENV) $(CARGO) watch --why -w crates -w Cargo.toml -w web/dist \
  $(if $(filter 1,$(CUDA)),-w kernel/src -w kernel/include -w kernel/vendor/src -w kernel/vendor/include) \
  -i 'crates/*/tests/**' \
  -x "run $(SERVER_CARGO_FLAGS) -- $(strip $(SERVER_FLAGS))"
.PHONY: watch
watch: export IGNIS_MK_GPU_CMD = $(WATCH_CMD)
watch: export IGNIS_MK_GPU_GUARD = $(if $(GPU_GUARDED),1,0)
watch: GPU_LOCK_WAIT = 0
watch: ## Rebuild + restart the server on every Rust change (cargo-watch; best with CUDA=0)
	@$(CARGO) watch --version >/dev/null 2>&1 || { echo "error: cargo-watch not installed"; echo "  fix: cargo install cargo-watch"; exit 1; }
	@$(if $(filter 1,$(CUDA)),echo "note: CUDA=1 reloads the whole artifact into VRAM on every change; CUDA=0 is the fast loop")
	$(if $(GPU_LOCKED),$(GPU_RUN),$(WATCH_CMD))

$(WEB_DEPS): web/package.json $(wildcard web/package-lock.json)
	$(NPM) --prefix web ci
	@touch "$@"

$(WEB_INDEX): $(WEB_INPUTS) $(if $(STRICT),,| $(WEB_DEPS))
ifdef STRICT
	@$(call stale_error,the Playground build,$@,$?,make web-build   (then make build to embed it))
else
	$(NPM) --prefix web run build
	@touch "$@"
endif

# ---------------------------------------------------------------------------
##@ Docs (the user guide's site, ADR 0066)
# ---------------------------------------------------------------------------

# docs/site builds the pages under docs/user; it has its own node_modules.
DOCS_DEPS := docs/site/node_modules/.package-lock.json

.PHONY: docs-install
docs-install: $(DOCS_DEPS) ## npm ci for the guide's site, only when its package-lock.json changed

# Astro runs as `node astro.mjs`, never through npm, for the reason Vite does
# (the `vite` helper above): Ctrl+C must stop it, not ask a batch-job question.
.PHONY: docs-dev
docs-dev: $(DOCS_DEPS) ## The guide's site with hot reload (http://localhost:4321/ignis/)
	cd docs/site && exec node node_modules/astro/bin/astro.mjs dev

.PHONY: docs-build
docs-build: $(DOCS_DEPS) ## Build the guide's site into docs/site/dist; a dead link fails it
	$(NPM) --prefix docs/site run build

.PHONY: docs-test
docs-test: $(DOCS_DEPS) ## The site's tests: links, sidebar, changelog (vitest)
	$(NPM) --prefix docs/site run test

# Against the dev mock unless PLAYGROUND_URL names a running Playground
# (http://127.0.0.1:8000/ui/); SCENES=chat-reply,monitor retakes only those.
.PHONY: docs-screenshots
docs-screenshots: $(DOCS_DEPS) $(WEB_DEPS) ## Retake the Playground's screenshots in docs/user/images/playground/ (installed Chrome)
	node docs/site/scripts/screenshots.mjs

.PHONY: docs-reference
docs-reference: ## Regenerate docs/user/reference/ from the code: fields, profiles, catalog, metrics, routes, CLI
	IGNIS_BLESS_USER_DOCS=1 $(CARGO) test -p ignis-server --test server_cpu $(CARGO_TARGET) user_docs_reference::

# The ADR and findings indexes, docs/adr/README.md and docs/findings/README.md,
# are generated from each file's frontmatter and never edited by hand. The
# scripts are the standard library alone; the records workflow
# runs records-check on every push. The ADR check
# also compares the ADRs with the merge base with origin/main (--since auto):
# an ADR rewritten in place passes (ADR 0081), and one that was accepted there
# and is proposed now is refused. It reads every live file too, for a citation
# of an ADR that has no file, and holds the list of removed ADRs,
# docs/adr/REMOVED.md, to the folder.
.PHONY: records
records: ## Regenerate the ADR and findings indexes from each file's frontmatter
	$(PYTHON) mk/adr-index.py --write
	$(PYTHON) mk/findings-index.py --write

.PHONY: records-check
records-check: ## The indexes' selftests, then their check: frontmatter, links both ways, index in sync, no accepted ADR proposed again, no citation of an ADR that is gone
	$(PYTHON) mk/adr-index.py --selftest
	$(PYTHON) mk/findings-index.py --selftest
	$(PYTHON) mk/adr-index.py --check --since auto
	$(PYTHON) mk/findings-index.py --check

# An ADR's length limit is soft: records-check prints a note for an ADR over it
# that the change added or rewrote, and passes. This lists every ADR over it,
# touched or not, and writes nothing.
.PHONY: records-long
records-long: ## List every ADR over the length limit with its length, the longest first
	@$(PYTHON) mk/adr-index.py --long

$(DOCS_DEPS): docs/site/package.json docs/site/package-lock.json
	$(NPM) --prefix docs/site ci
	@touch "$@"

# ---------------------------------------------------------------------------
##@ Test & quality
# ---------------------------------------------------------------------------

.PHONY: test
test: ## cargo test, workspace-wide (CPU only, never touches the GPU)
	$(CARGO) test --workspace $(CARGO_TARGET)

# The test targets that read a fixture only the owner's machine holds, listed
# in mk/machine-local-tests.txt (GitHub #709): on CI they print a skip and
# pass, here they run for real. Once per release, before the tag
# (docs/user/contributing/releases.md); CPU only, so it takes no GPU lock.
.PHONY: test-machine-local
test-machine-local: ## The machine-local test targets, run for real: once per release, before the tag (CPU only)
	@CARGO='$(CARGO)' bash mk/test-machine-local.sh $(CARGO_TARGET)

.PHONY: test-web
test-web: $(WEB_DEPS) ## Playground unit tests (vitest)
	$(NPM) --prefix web run test

# The connector skill's scripts (spec #656): plain Node, no dependencies, so
# no `npm ci`. `node --test` from inside the folder, since Node 22 reads a
# directory argument as a module to run, not a folder to search.
.PHONY: test-connector
test-connector: ## The connector skill's script tests (node --test, no dependencies)
	cd connector && $(NODE) --test

.PHONY: typecheck-web
typecheck-web: $(WEB_DEPS) ## Playground TypeScript check
	$(NPM) --prefix web run typecheck

.PHONY: check
check: ## cargo check, every target of every crate
	$(CARGO) check --workspace --all-targets $(CARGO_TARGET) $(CHECK_FEATURES)

.PHONY: clippy
clippy: ## cargo clippy, every target of every crate
	$(CARGO) clippy --workspace --all-targets $(CARGO_TARGET) $(WORKSPACE_FEATURES)

# The independent JSON Schema validator structured output's served answers are
# checked with (tools/grammar-check, spec #287), in the venv the tests look
# for. Without it they skip that check, saying so; CI installs the same
# requirements, and there a missing validator fails them.
GRAMMAR_VENV := .scratch/grammar-venv

.PHONY: grammar-venv
grammar-venv: ## The Python venv the structured-output tests validate answers with (.scratch/grammar-venv)
	$(PYTHON) -m venv $(GRAMMAR_VENV)
	@py=$(GRAMMAR_VENV)/bin/python; [ -x "$$py" ] || py=$(GRAMMAR_VENV)/Scripts/python.exe; \
	  "$$py" -m pip install --quiet --disable-pip-version-check -r tools/grammar-check/requirements.txt && echo "$$py"

.PHONY: test-all
test-all: test typecheck-web test-web test-connector docs-test docs-build ## Everything CPU-side: cargo test + web typecheck + vitest + the skill's node tests + the guide's build

.PHONY: ci
ci: version-check swagger-ui-check check test-all ## What a CI job would run (no GPU)

# ---------------------------------------------------------------------------
##@ Release
# ---------------------------------------------------------------------------

# `make version-bump` takes exactly one of T= and V=. Recursive on purpose:
# $(error) fires when the recipe expands this, so naming neither is an error
# of the bump target alone, not of parsing the Makefile.
VERSION_BUMP_USAGE := usage: make version-bump T=patch|minor|major -- or -- make version-bump V=x.y.z
VERSION_BUMP_ARGS = $(strip   $(if $(and $(strip $(T)),$(strip $(V))),     $(error name T= or V=, not both),     $(if $(strip $(V)),       set $(strip $(V)),       $(if $(strip $(T)),         bump $(strip $(T)),         $(error $(VERSION_BUMP_USAGE))))))

.PHONY: version
version: ## Print the version every release file declares
	@$(VERSION_TOOL) show

.PHONY: version-check
version-check: ## The release workflow's version comparison, plus the two lockfiles
	@$(VERSION_TOOL) check

.PHONY: version-bump
version-bump: ## Bump the release version (T=patch|minor|major, or V=x.y.z[-rc.1])
	@$(VERSION_TOOL) $(VERSION_BUMP_ARGS)

# FROM defaults to the last v* tag and TO to HEAD, so a bare `make changelog`
# drafts the release being prepared. TO without FROM would land in $1 and
# silently draft the wrong range, so it is refused rather than guessed.
CHANGELOG_ARGS = $(strip   $(if $(and $(strip $(TO)),$(if $(strip $(FROM)),,x)),     $(error TO= needs FROM= -- usage: make changelog [FROM=v0.1.1 [TO=v0.1.2]]))   $(strip $(FROM)) $(strip $(TO)))

.PHONY: changelog
changelog: ## Draft the release notes since the last tag (FROM=/TO= for another range)
	@$(CHANGELOG_TOOL) $(CHANGELOG_ARGS)

# Not part of `make ci`: it drives the real files and puts them back with
# git, and a check that writes to tracked files has no business inside one.
.PHONY: version-selftest
version-selftest: ## Test the version tool itself -- both implementations, compared
	@bash mk/version-selftest.sh

# This one builds its own repository under a temp directory and stubs gh, so
# unlike version-selftest it writes nothing and reaches nothing -- it could
# join `make ci` the day CI runs the Makefile's own tests.
.PHONY: changelog-selftest
changelog-selftest: ## Test the changelog draft -- a throwaway repo, a stubbed gh
	@bash mk/changelog-selftest.sh

# The hook reads only the message file it is handed, so its test writes
# nothing outside a temp directory either.
.PHONY: commit-msg-selftest
commit-msg-selftest: ## Test the commit-message hook, .githooks/commit-msg
	@bash mk/commit-msg-selftest.sh

# Two temp directories stand in for the installed pin and the vendored copy,
# so it needs no npm; the release workflow's test job runs it on both hosts.
.PHONY: swagger-ui-check-selftest
swagger-ui-check-selftest: ## Test the vendored Swagger UI check, mk/swagger-ui-check.sh
	@bash mk/swagger-ui-check-selftest.sh

# The release builds' CUDA check reads only the files it is handed, so its
# test is temp files too; the release workflow's Linux test job runs it.
.PHONY: cuda-build-check-selftest
cuda-build-check-selftest: ## Test the release builds' CUDA check, mk/cuda-build-check.sh
	@bash mk/cuda-build-check-selftest.sh

# Fake CUDA roots and a fake cmake under a temp directory; it runs under any
# bash, and the release workflow's test job runs it on both hosts.
.PHONY: doctor-selftest
doctor-selftest: ## Test make doctor's CUDA checks on Linux, mk/linux/doctor.sh
	@bash mk/linux/doctor-selftest.sh

# A hand-written `cargo metadata` and a cargo stub that only records its
# commands, so it builds nothing; the release workflow's test job runs it
# (shard 1 of each host) before the shards it plans are trusted.
.PHONY: test-shard-selftest
test-shard-selftest: ## Test the CI test job's shard plan, mk/test-shard.sh
	@bash mk/test-shard-selftest.sh

# A temp list and a stand-in cargo, so it builds nothing; the release
# workflow's test job runs it on both hosts.
.PHONY: test-machine-local-selftest
test-machine-local-selftest: ## Test make test-machine-local's script, mk/test-machine-local.sh
	@bash mk/test-machine-local-selftest.sh

# The GPU lock and the scripts around it on stand-ins under a temp directory
# (GitHub #707): no card, no build, and neither the machine's lock nor the
# profile's marker is touched. mk/windows/gpu-lock-selftest.ps1 on Windows,
# mk/linux/gpu-lock-selftest.sh and the profile's on Linux; the release
# workflow's test job runs them on both hosts.
.PHONY: gpu-lock-selftest
gpu-lock-selftest: ## Test the GPU lock: guard, start/stop, gpu-run, the profile (stand-ins, no card)
	@$(GPU_LOCK_SELFTEST)

# ---------------------------------------------------------------------------
##@ GPU (one run on the card at a time -- docs/agents/testing.md)
# ---------------------------------------------------------------------------

# The GPU lock (GitHub #707, ADR 0006): one per card, naming its holder (pid,
# worktree, command). make start / run / run-ui take it for the server, make
# watch for its cargo-watch, and make stop frees it; the guard refuses at once
# while someone else holds it; a GPU test, gpu-run and the profile wait for it
# up to GPU_LOCK_WAIT seconds.
# It is added beside the preflight marker and the process check.
.PHONY: gpu-status
gpu-status: ## VRAM in use + every process that may hold the card + the GPU lock's holder
	@$(GPU_STATUS)

.PHONY: gpu-guard
gpu-guard: ## Refuse when the GPU is held (the GPU lock, ninfer, another ignis, a GPU test)
	@$(GPU_GUARD)

.PHONY: gpu-profile
gpu-profile: ## The explicit GPU test profile under the GPU lock (GPU_PROFILE_ARGS: -Test a,b / --test a --test b, -SkipKernelBuild / --skip-kernel-build, ...)
	$(GPU_PROFILE)

# The profile's quick tier (#892): the GPU test files of mk/gpu-tests.txt
# whose areas the diff against GPU_QUICK_BASE touches, and the canaries, as
# crates/gpu-plan chooses them; DRY_RUN=1 prints the plan and the commands
# and leaves before any build or the lock.
.PHONY: gpu-profile-quick
gpu-profile-quick: ## The GPU profile's quick tier, chosen by the diff's areas (GPU_QUICK_BASE=main, GPU_QUICK_SKIP=a,b, DRY_RUN=1)
	$(GPU_PROFILE_QUICK)

# The minimal tier (#892): the canaries, one representative per area the diff
# touches and the quick files it changes, from the same variables.
.PHONY: gpu-profile-minimal
gpu-profile-minimal: ## The GPU profile's minimal tier: one representative per touched area (GPU_QUICK_BASE=main, GPU_QUICK_SKIP=a,b, DRY_RUN=1)
	$(GPU_PROFILE_MINIMAL)

# The stale copies in this worktree's target (#906): cargo never deletes an
# old artifact, so each test or bin executable relinked under a new hash
# leaves its old copy, with its .pdb, in deps/. Of each unit (an executable
# and its features, as cargo's fingerprint names them) every copy but the
# newest goes, with its own files, and so does the incremental directory of
# each unit a later compile of its key replaced; crates/gpu-plan chooses them,
# and the GPU profile does the same after its builds. DRY_RUN=1 names them and
# deletes nothing.
.PHONY: target-sweep
target-sweep: ## Delete the stale copies of the test and bin executables in the target's deps/ and the stale units' incremental dirs, the newest of each kept (DRY_RUN=1 names them)
	$(CARGO) run --quiet -p ignis-gpu-plan $(CARGO_TARGET) --bin gpu-plan -- --sweep --deps '$(CARGO_TARGET_DIR)/$(TARGET_TRIPLE)/debug/deps' $(if $(filter 1,$(DRY_RUN)),--dry-run)

# CMD is one sh line, passed as written ($HOME reaches sh, not make): an
# in-process example (span_logits) or a server started by hand for a bench.
# ignis-bench against a server make start started needs none: the server
# holds the lock.
.PHONY: gpu-run
gpu-run: export IGNIS_MK_GPU_CMD = $(value CMD)
gpu-run: ## Run CMD under the GPU lock: waits up to GPU_LOCK_WAIT s for it, runs the guard (make gpu-run CMD="cargo run ...")
	@$(GPU_RUN)

.PHONY: kernel-test
kernel-test: export IGNIS_MK_GPU_CMD = $(KERNEL_TEST)
kernel-test: ## Kernel leaf op tests via CTest (needs the GPU; under the GPU lock, as gpu-run)
	@$(GPU_RUN)

# GitHub #778: the 27B's decode rounds served, executable against executable
# (ignis-bench round-arms), under the GPU lock as gpu-run: B is
# ROUND_ARMS_BASELINE, a release ignis-server of the commit compared against;
# N1 is ROUND_ARMS_BRANCH (this tree's release build), N0 the same under
# IGNIS_EXTENDED_ONE_PASS=0. The scenario starts and stops each leg's server
# itself. ROUND_ARMS_BATCH is drafts15, drafts7 or plain; ROUND_ARMS_ARGS
# passes the rest (--legs, --reps, --cells, --prompts).
ROUND_ARMS_BATCH ?= drafts15
ROUND_ARMS_BRANCH ?= $(SERVER_BIN)
ROUND_ARMS_OUT ?= .scratch/round-arms/$(ROUND_ARMS_BATCH)
.PHONY: bench-round-arms
bench-round-arms: export IGNIS_MK_GPU_CMD = '$(BIN_DIR)/ignis-bench$(EXE)' round-arms --baseline '$(ROUND_ARMS_BASELINE)' --branch '$(ROUND_ARMS_BRANCH)' --artifact '$(ARTIFACT)' --batch $(ROUND_ARMS_BATCH) --out '$(ROUND_ARMS_OUT)' $(ROUND_ARMS_ARGS)
bench-round-arms: ## The 27B's rounds served, ROUND_ARMS_BASELINE's ignis-server against this build's (#778), under the GPU lock
	@test -n "$(ROUND_ARMS_BASELINE)" || { echo "error: ROUND_ARMS_BASELINE=<a release ignis-server to compare against> is required"; exit 2; }
	@test -f "$(ROUND_ARMS_BRANCH)" || { echo "error: $(ROUND_ARMS_BRANCH) is missing: make build"; exit 2; }
	$(CARGO) build -p ignis-bench $(CARGO_TARGET) --profile $(PROFILE)
	@$(GPU_RUN)

# GitHub #999: the decisions' scenario (ignis-bench decisions) against the
# server make start is running at BIND: the authored decisions, the
# entailment set and the twin set through /v1/decide under each value of
# undetermined, and a table of what is right, how the undetermined share
# separates the twins, how often each level of confidence is right, and a
# decision's time. Like bench-overtake it takes no GPU lock (the server holds
# it). DECISIONS_LABEL names the run in the table (a wording of the
# undetermined option is the server's own: one run, one start or one PATCH);
# DECISIONS_ARGS passes the rest (--efforts, --orders both, --sets,
# --undetermined, --out). Exit 3: the model serves no decision.
DECISIONS_LABEL ?=
DECISIONS_ARGS ?=
.PHONY: bench-decisions
bench-decisions: ## The decisions' scenario against the running server (BIND): the three sets under off, hidden and answer, the pointing scenes and the locate questions once each, and their table (#999, #1021)
	@$(GPU_STATUS)
	$(CARGO) build -p ignis-bench $(CARGO_TARGET) --profile $(PROFILE)
	'$(BIN_DIR)/ignis-bench$(EXE)' decisions --endpoint '$(SERVER_URL)' $(if $(DECISIONS_LABEL),--label '$(DECISIONS_LABEL)') $(DECISIONS_ARGS)

# GitHub #776: the overtake share's acceptance scenario (ignis-bench overtake)
# against the server make start is running at BIND. That server holds the GPU
# lock (make start takes it, make stop frees it), so the bench, a client, does
# not take it again -- gpu-run would wait out GPU_LOCK_WAIT on the server's own
# lock -- and the lock's holder is printed first. The card profile is the
# server's own (make start ARGS='--profile rtx-16gb'); PROFILE stays the cargo
# profile. OVERTAKE_SHARE is the second run's share (empty: the one the server
# runs with); OVERTAKE_ARGS passes the rest (--long-tokens, --margin, --out).
OVERTAKE_SHARE ?=
OVERTAKE_ARGS ?=
.PHONY: bench-overtake
bench-overtake: ## The overtake share's scenario against the running server (BIND), share 0 then the configured share (#776)
	@$(GPU_STATUS)
	$(CARGO) build -p ignis-bench $(CARGO_TARGET) --profile $(PROFILE)
	'$(BIN_DIR)/ignis-bench$(EXE)' overtake --endpoint '$(SERVER_URL)' $(if $(OVERTAKE_SHARE),--share $(OVERTAKE_SHARE)) $(OVERTAKE_ARGS)

# GitHub #1005: structured output's acceptance scenario (ignis-bench
# structured) against the server make start is running at BIND: the same JSON
# answer free and held to a schema, a tool call free and strict, alone and
# beside other requests. Like bench-overtake it takes no GPU lock (the server
# holds it). The drafter is the one the server was started with (make start
# SPEC=dflash2, SPEC=mtp, SPEC=off): one run is one start, STRUCTURED_LABEL
# names it in the table. STRUCTURED_ARGS passes the rest (--repeats,
# --neighbours, --out). Exit 3: the model serves no held kind, no figure.
STRUCTURED_LABEL ?=
STRUCTURED_ARGS ?=
.PHONY: bench-structured
bench-structured: ## Structured output's scenario against the running server (BIND): a JSON answer and a tool call, free and held, alone and beside others (#1005)
	@$(GPU_STATUS)
	$(CARGO) build -p ignis-bench $(CARGO_TARGET) --profile $(PROFILE)
	'$(BIN_DIR)/ignis-bench$(EXE)' structured --endpoint '$(SERVER_URL)' $(if $(STRUCTURED_LABEL),--label '$(STRUCTURED_LABEL)') $(STRUCTURED_ARGS)

# GitHub #787: Flash-Next's expert cache levers off and on (ignis-bench
# expert-cache), under the GPU lock as gpu-run. The bench starts and stops
# EXPERT_CACHE_SERVER (this tree's release build) itself, a launch a pass, on
# MODEL=flash-next's ARTIFACT, at EXPERT_CACHE_LOAD: 16gb (#526's settings) or
# 32gb (the rtx5090 profile, MTP at two drafts, g3's prompts cut from
# EXPERT_CACHE_CORPUS, a token bank no default names: 32gb requires it).
# EXPERT_CACHE_ARGS passes the rest (--off-only, --passes, the thresholds,
# --server-arg).
EXPERT_CACHE_LOAD ?= 16gb
EXPERT_CACHE_SERVER ?= $(SERVER_BIN)
EXPERT_CACHE_CORPUS ?=
EXPERT_CACHE_OUT ?= .scratch/expert-cache/$(EXPERT_CACHE_LOAD)
.PHONY: bench-expert-cache
bench-expert-cache: export IGNIS_MK_GPU_CMD = '$(BIN_DIR)/ignis-bench$(EXE)' expert-cache --load $(EXPERT_CACHE_LOAD) --server '$(EXPERT_CACHE_SERVER)' --artifact '$(ARTIFACT)' $(if $(filter 32gb,$(EXPERT_CACHE_LOAD)),--corpus '$(EXPERT_CACHE_CORPUS)') --out '$(EXPERT_CACHE_OUT)' $(EXPERT_CACHE_ARGS)
bench-expert-cache: ## Flash-Next's expert cache levers off and on at EXPERT_CACHE_LOAD (16gb, 32gb), a launch a pass, the verdict against #781's thresholds (#787), under the GPU lock
	@test "$(MODEL_FAMILY)" = flash-next || { echo "error: MODEL=flash-next is required: its ARTIFACT is the one the bench launches"; exit 2; }
	@test -f "$(EXPERT_CACHE_SERVER)" || { echo "error: $(EXPERT_CACHE_SERVER) is missing: make build CUDA=1"; exit 2; }
	@test "$(EXPERT_CACHE_LOAD)" != 32gb || test -n "$(EXPERT_CACHE_CORPUS)" || { echo "error: EXPERT_CACHE_LOAD=32gb needs EXPERT_CACHE_CORPUS=<bank.ids>: g3's prompts are cut from it"; exit 2; }
	$(CARGO) build -p ignis-bench $(CARGO_TARGET) --profile $(PROFILE)
	@$(GPU_RUN)

# GitHub #807: Qwen4-35B-A3B measured (ignis-bench qwen4), under the GPU lock,
# refused at once while anything else holds it (GPU_LOCK_WAIT=0, as make start)
# or computes on the card. The bench starts and stops QWEN4_SERVER (this tree's
# release build) itself, a launch a setting, on ARTIFACT and the MTP companion
# beside it, and prints one table and the rtx5090 profile's defaults that
# follow. QWEN4_ARGS passes the rest (--lanes, --chunks, the thresholds).
QWEN4_SERVER ?= $(SERVER_BIN)
QWEN4_OUT ?= .scratch/qwen4
.PHONY: bench-qwen4
bench-qwen4: export IGNIS_MK_GPU_CMD = '$(BIN_DIR)/ignis-bench$(EXE)' qwen4 --server '$(QWEN4_SERVER)' --artifact '$(ARTIFACT)' --out '$(QWEN4_OUT)' $(QWEN4_ARGS)
bench-qwen4: GPU_LOCK_WAIT = 0
bench-qwen4: ## Qwen4-35B-A3B on the card: one table and the profile's defaults it chooses (#807), under the GPU lock (MODEL=qwen4-35b-a3b ARTIFACT=...)
	@test "$(MODEL_FAMILY)" = qwen4 || { echo "error: MODEL=qwen4-35b-a3b is required"; exit 2; }
	@test -f "$(ARTIFACT)" || { echo "error: ARTIFACT=<the model's .ninfer> is required, its MTP companion beside it: no file at '$(ARTIFACT)'"; exit 2; }
	@test -f "$(QWEN4_SERVER)" || { echo "error: $(QWEN4_SERVER) is missing: make build CUDA=1"; exit 2; }
	$(CARGO) build -p ignis-bench $(CARGO_TARGET) --profile $(PROFILE)
	@$(GPU_RUN)

# GitHub #811: two builds of the server compared on Qwen4-35B-A3B
# (ignis-bench qwen4-compare), under the GPU lock as gpu-run, which waits for it.
# The bench starts and stops each build itself, QWEN4_BASELINE first and
# QWEN4_CANDIDATE (this tree's release build) after it, each start in mirrored
# order, on ARTIFACT and the MTP companion beside it, and prints which writes
# faster and answers sooner and where the time of each goes. With no
# QWEN4_BASELINE it measures QWEN4_CANDIDATE alone, started as often. The
# recorded agent requests are QWEN4_AGENT_TRACE's (never committed: without
# the file the run says so and measures the rest).
# QWEN4_COMPARE_ARGS passes the rest (--drafting, --at-once, --starts, --16gb, --12gb,
# --solo-widths, --read-tokens, --prompts synthetic, --smoke).
QWEN4_BASELINE ?=
QWEN4_CANDIDATE ?= $(SERVER_BIN)
QWEN4_COMPARE_OUT ?= .scratch/qwen4-compare
QWEN4_AGENT_TRACE ?= bench/traces/reuse-191-trace.jsonl
.PHONY: bench-qwen4-compare
bench-qwen4-compare: export IGNIS_MK_GPU_CMD = '$(BIN_DIR)/ignis-bench$(EXE)' qwen4-compare --baseline '$(or $(QWEN4_BASELINE),$(QWEN4_CANDIDATE))' $(if $(QWEN4_BASELINE),--candidate '$(QWEN4_CANDIDATE)') --artifact '$(ARTIFACT)' --agent-trace '$(QWEN4_AGENT_TRACE)' --out '$(QWEN4_COMPARE_OUT)' $(QWEN4_COMPARE_ARGS)
bench-qwen4-compare: ## Two builds compared on Qwen4-35B-A3B and where their time goes (#811), under the GPU lock (MODEL=qwen4-35b-a3b ARTIFACT=... QWEN4_BASELINE=...)
	@test "$(MODEL_FAMILY)" = qwen4 || { echo "error: MODEL=qwen4-35b-a3b is required"; exit 2; }
	@test -f "$(ARTIFACT)" || { echo "error: ARTIFACT=<the model's .ninfer> is required, its MTP companion beside it: no file at '$(ARTIFACT)'"; exit 2; }
	@test -f "$(QWEN4_CANDIDATE)" || { echo "error: $(QWEN4_CANDIDATE) is missing: make build CUDA=1"; exit 2; }
	@test -z "$(QWEN4_BASELINE)" || test -f "$(QWEN4_BASELINE)" || { echo "error: QWEN4_BASELINE=$(QWEN4_BASELINE): no such server"; exit 2; }
	$(CARGO) build -p ignis-bench $(CARGO_TARGET) --profile $(PROFILE)
	@$(GPU_RUN)

# ---------------------------------------------------------------------------
##@ Clean
# ---------------------------------------------------------------------------

.PHONY: clean
clean: ## Remove this profile's server binary and stamp (cheap)
	rm -f "$(SERVER_BIN)" "$(SERVER_STAMP)"

.PHONY: clean-web
clean-web: ## Remove web/dist
	rm -rf web/dist

.PHONY: clean-kernel
clean-kernel: ## Remove kernel/build (the next CUDA build reconfigures)
	rm -rf kernel/build

.PHONY: clean-runtime
clean-runtime: ## Remove the background server's pid file and logs
	rm -f "$(SERVER_PID)" "$(SERVER_LOG)" "$(SERVER_LOG).err"

.PHONY: distclean
distclean: clean-web clean-kernel clean-runtime ## Everything: cargo clean + web deps + kernel build
	$(CARGO) clean
	rm -rf web/node_modules

.PHONY: flags-selftest
flags-selftest: ## Test the engine-flag plumbing -- the speculation knobs arrive as real arguments
	@bash mk/flags-selftest.sh

.PHONY: local-env-selftest
local-env-selftest: ## Test local.mk's lookup from any worktree, the machine paths' exports and refusals, and the kernel build leaving its caller's environment as it was
	@bash mk/local-env-selftest.sh
