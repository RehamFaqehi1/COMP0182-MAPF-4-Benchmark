SHELL := /bin/bash
.PHONY: build check doctor test
build:
	$(MAKE) -C task1 build
	$(MAKE) -C task2 build
check:
	python3 check_offline.py
doctor:
	python3 field.py doctor
test:
	@status=0; (cd task1 && PYTHONPATH="$$PWD/packages/mission:$$PYTHONPATH" python3 -m unittest discover -s tests) || status=1; \
	(cd task2 && TASK2_PLANNER=exercises TEST_CLEARANCE=1 python3 -m unittest discover -s tests -t .) || status=1; exit $$status

# Task 2 extensions. These targets never select a physical session.
ALGORITHM ?= doors
ZENOH ?= 1
.PHONY: plan2 task2 mapf-test
plan2: ## Compute and validate a saved-map swap without ROS
	python3 task2/scripts/mapf_demo.py --algorithm "$(ALGORITHM)" $(if $(SERIES),--series "$(SERIES)")

task2: ## Start one isolated diagonal Gazebo swap with live simulated costmaps
	python3 rehearse.py sim-swap $(if $(filter 1,$(ZENOH)),--zenoh) --diagonal --both-maps --algorithm "$(ALGORITHM)"

mapf-test: ## Extension tests only, no ROS required
	@cd task2 && python3 -m unittest discover -s tests -t . -p 'test_mapf_*.py' -v
	@cd task1 && PYTHONPATH="$$PWD/tests:$$PWD/packages/mission:$$PYTHONPATH" python3 -m unittest -v test_field_session.FieldSession.test_mapf_extensions_use_separate_reviewed_dual_costmap_plans

# One command starts ONE simulation. Comparison only reads saved files.
.PHONY: record2 compare2
record2:
	python3 task2/scripts/record_benchmark.py --series "$(SERIES)" --algorithm "$(ALGORITHM)" $(if $(filter 1,$(ZENOH)),--zenoh)

compare2:
	python3 task2/scripts/compare_benchmark.py --series "$(SERIES)" --session "$(SESSION)" --trials "$(TRIALS)" $(if $(filter offline,$(MODE)),--offline)
