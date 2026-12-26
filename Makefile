PYTHON ?= python3
PP45 := projects/pp45
export PYTHONDONTWRITEBYTECODE := 1
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export MKL_NUM_THREADS := 1
export NUMEXPR_NUM_THREADS := 1

.PHONY: help lesson build demo test verify audit
help:
	@echo 'lesson   跑得快第一课，先炸还是直接走完'
	@echo 'demo     同牌换座对弈，可指定 ARGS="--a deep --b safe --seed 751500001 --moves"'
	@echo 'build    构建 PP45 本地推理库'
	@echo 'test     验证第一期裁判、牌谱与换座逻辑'
	@echo 'verify   检查归档文件完整性'
	@echo 'audit    复核 V11 到 League13 主赛与补充实验，耗时较长'
lesson:
	cd $(PP45) && "$(PYTHON)" -B -m pp45.review
build:
	cd $(PP45) && "$(PYTHON)" -B -c "from v12.player import build; build()"
demo: build
	"$(PYTHON)" -B arena/pp45_match.py $(ARGS)
test:
	cd $(PP45) && "$(PYTHON)" -B -m pp45.verify --fast
	"$(PYTHON)" -B -m unittest discover -s arena -p 'test_*.py'
verify:
	"$(PYTHON)" -B benchmarks/check_archive.py
audit: verify build
	cd $(PP45) && "$(PYTHON)" -B -m v11.verify --replay-only
	cd $(PP45) && "$(PYTHON)" -B -m v12.verify
	cd $(PP45) && "$(PYTHON)" -B -m v12.verify_extra
	cd $(PP45) && "$(PYTHON)" -B -m unittest v13.test_response
	cd $(PP45) && "$(PYTHON)" -B -m v13.verify
	cd $(PP45) && "$(PYTHON)" -B -m league13.recheck
	cd $(PP45) && "$(PYTHON)" -B -m league13.check_next
	cd $(PP45) && "$(PYTHON)" -B -m league13.supplement_check fresh
	"$(PYTHON)" -B benchmarks/check_archive.py
