PYTHON ?= python3
PP45 := projects/pp45
export PYTHONDONTWRITEBYTECODE := 1
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export MKL_NUM_THREADS := 1
export NUMEXPR_NUM_THREADS := 1

.PHONY: help lesson goals practice build demo test verify audit stage1 reproduce-stage1 up down test-services check-games
help:
	@echo 'up       启动跑得快、掼蛋和斗地主的本机完整服务'
	@echo 'down     停止本机服务，保留牌局和练习记录'
	@echo 'test-services  检查三款游戏、网页接口、管理入口和部署器'
	@echo 'check-games    复核掼蛋和斗地主的冻结牌谱与训练实验'
	@echo 'goals    比较第一课的胜率、净分与综合策略'
	@echo 'practice 报单练习，可指定 ARGS="--count 5 --objective win"'
	@echo 'stage1   验证三目标、数学证书、完整牌谱、开局实验和教学题库'
	@echo 'reproduce-stage1  从头重算第一阶段全部数据并比对，耗时较长'
	@echo 'lesson   跑得快第一课，先炸还是直接走完'
	@echo 'demo     同牌换座对弈，可指定 ARGS="--a deep --b safe --seed 751500001 --moves"'
	@echo 'build    构建已安装游戏的本地推理库'
	@echo 'test     验证第一期裁判、牌谱与换座逻辑'
	@echo 'verify   检查归档文件完整性'
	@echo 'audit    复核 V11 到 League13 主赛与补充实验，耗时较长'
up:
	./playlemma up pp45 guandan doudizhu --mode full $(ARGS)
down:
	./playlemma down $(ARGS)
test-services: build
	"$(PYTHON)" -B -m unittest services.test_service manager.test_manager projects.guandan.test_guandan projects.doudizhu.test_game engines.doudizhu.test_v9 engines.guandan.test_omni deploy.test_deploy
check-games:
	"$(PYTHON)" -B -m benchmarks.guandan.run check
	"$(PYTHON)" -B -m benchmarks.guandan.learn check
	"$(PYTHON)" -B -m benchmarks.doudizhu.arena --check
	"$(PYTHON)" -B -m benchmarks.doudizhu.train_bid --check
	"$(PYTHON)" -B -m benchmarks.doudizhu.paired --check
	"$(PYTHON)" -B -m benchmarks.doudizhu.followup --check
goals:
	"$(PYTHON)" -B -m engines.pp45
practice:
	"$(PYTHON)" -B academy/pp45/train.py practice $(ARGS)
lesson:
	cd $(PP45) && "$(PYTHON)" -B -m pp45.review
build:
	if [ -d $(PP45) ]; then (cd $(PP45) && "$(PYTHON)" -B -c "from v12.player import build; build()"); fi
	if [ -f engines/guandan/omni/weights.json ]; then "$(PYTHON)" -B -c "from engines.guandan.omni import prepare; prepare()"; fi
	if [ -f engines/pp45/p3/p3.bin ]; then PYTHONPATH=$(PP45) "$(PYTHON)" -B -c "from engines.pp45.p3 import prepare; prepare()"; fi
	if [ -f engines/pp45/p8/p5.bin ]; then PYTHONPATH=$(PP45) "$(PYTHON)" -B -c "from engines.pp45.p8 import prepare; prepare()"; fi
	if [ -f engines/doudizhu/v9.py ] && [ -f engines/doudizhu/v9_weights.bin ]; then "$(PYTHON)" -B -c "from engines.doudizhu.v9 import build; build()"; fi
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

stage1: verify build test
	"$(PYTHON)" -B -m unittest discover -s research/pp45 -p 'test_*.py'
	"$(PYTHON)" -B -m unittest research.pp45_full.test_run benchmarks.v14.test_opening engines.pp45.test_objectives
	"$(PYTHON)" -B -m unittest discover -s academy/pp45 -p 'test_*.py'
	"$(PYTHON)" -B research/pp45/experiment.py
	"$(PYTHON)" -B research/pp45_full/run.py
	"$(PYTHON)" -B -m engines.pp45.experiment --check
	"$(PYTHON)" -B benchmarks/v14/opening.py
	"$(PYTHON)" -B benchmarks/stage1/check.py
	"$(PYTHON)" -B benchmarks/stage1/matches.py
reproduce-stage1: stage1
	"$(PYTHON)" -B benchmarks/stage1/reproduce.py
	"$(PYTHON)" -B research/pp45_full/run.py --rerun
	"$(PYTHON)" -B benchmarks/v14/opening.py --rerun
	"$(PYTHON)" -B benchmarks/stage1/matches.py --rerun
	"$(PYTHON)" -B benchmarks/check_archive.py
