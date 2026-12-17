ENV_FILE ?= .env
-include $(ENV_FILE)

# record caller origins before assigning defaults
$(foreach name,ROBOT_NAME ROS_DOMAIN_ID USE_SIM_TIME ROS_LOCALHOST_ONLY GUI MAP TURTLEBOT3_MODEL CAMERA_TOPIC,\
  $(eval ENV_ORIGIN_$(name) := $(origin $(name))))

##@ Variables
## Full robot namespace such as tb_ada
export ROBOT_NAME ?=
## DDS domain assigned by the demonstrator
export ROS_DOMAIN_ID ?=
## Use the simulation clock
export USE_SIM_TIME ?= true
## Keep ROS traffic on this machine
export ROS_LOCALHOST_ONLY ?= 1
## Open the simulator GUI
export GUI ?= true
## Map YAML to load
export MAP ?= maps/arena.yaml
## TurtleBot3 model
export TURTLEBOT3_MODEL ?= burger
## Override the decoded image topic for the camera check
export CAMERA_TOPIC ?=
export REAL_SPEED ?= 0.12
## Lab 7 short routes or bounded cost-aware detours
export LAB7_ROUTE ?= shortest
# Never inherit a survey from a different terminal's environment.
ifneq ($(origin MISSION_DIR),command line)
  MISSION_DIR :=
endif
export MISSION_DIR

# make settings
SHELL := /bin/bash
.DEFAULT_GOAL := help

# configuration: .env, shell, defaults
DEFAULT_VARS := USE_SIM_TIME ROS_LOCALHOST_ONLY GUI MAP TURTLEBOT3_MODEL
CONFIG_VARS := ROBOT_NAME ROS_DOMAIN_ID $(DEFAULT_VARS) CAMERA_TOPIC

# mast-head
COLOUR_RESET  := \033[0m
COLOUR_YELLOW := \033[33m
COLOUR_CYAN   := \033[36m
DISPLAY_GOALS := $(if $(MAKECMDGOALS),$(MAKECMDGOALS),help)
source_of = $(strip $(or \
  $(if $(filter command line,$(origin $(1))),command line),\
  $(if $(filter file,$(ENV_ORIGIN_$(1))),$(ENV_FILE)),\
  $(if $(findstring environment,$(ENV_ORIGIN_$(1))),shell),\
  $(if $(filter $(1),$(DEFAULT_VARS)),Makefile default,unset)))

# commands
PYTHON ?= bash scripts/python.sh
ROS_BASE := source /opt/ros/humble/setup.bash && if [[ -f "$$HOME/turtlebot3_ws/install/local_setup.bash" ]]; then source "$$HOME/turtlebot3_ws/install/local_setup.bash"; fi &&
ROS_OVERLAY := $(ROS_BASE) source ros2_ws/install/setup.bash &&
# Only the pure-Python mission package is needed by survey and mission clients.
# Sourcing the video and planner libraries on a WSL Windows mount can add
# several seconds per invocation. Keep the full overlay for nav and RViz.
ROS_MISSION := $(ROS_OVERLAY)
ifneq ($(strip $(FIELD_SESSION)),)
  ifneq ($(wildcard ros2_ws/install/mission/share/mission/local_setup.bash),)
    ROS_MISSION := $(ROS_BASE) source ros2_ws/install/mission/share/mission/local_setup.bash &&
  endif
endif
EXPLORE_DIR := ros2_ws/src/m-explore-ros2
EXPLORE_URL := https://github.com/robo-friends/m-explore-ros2.git
EXPLORE_REV := 326cf8a0b487c34246bb8f3326afbcd69576dc60

.PHONY: mast-head help require-robot require-sim build sim localise mapping nav \
	rviz teleop pose explore mission check check-hardware check-mission-config locate seek

mast-head:
ifeq ($(strip $(FIELD_SESSION)),)
	@printf '$(COLOUR_CYAN)==>$(COLOUR_RESET) Lab 7: ArUco Markers and CV\n'
	@printf '$(COLOUR_CYAN)==>$(COLOUR_RESET) Command: $(COLOUR_YELLOW)%s$(COLOUR_RESET)\n' '$(DISPLAY_GOALS)'
	@printf '\n$(COLOUR_CYAN)ROS variables: $(COLOUR_RESET)\n'
	@args=( $(foreach name,$(CONFIG_VARS),"$(name):$(call source_of,$(name))") ); \
	for spec in "$${args[@]}"; do \
		name=$${spec%%:*}; source=$${spec#*:}; \
		printf '  %s: $(COLOUR_YELLOW)%s$(COLOUR_RESET) (source: %s)\n' "$$name" "$${!name:-<unset>}" "$$source"; \
	done
	@printf '\n'

endif
##@ Main commands
help: mast-head ## Show available commands
	@printf '\nUsage: $(COLOUR_YELLOW)make <command> [VARIABLE=value]$(COLOUR_RESET)\n'
	@awk '\
		function row(name, text) { printf "  %-17s %s\n", name, text } \
		FNR == 1 { note = "" } \
		{ sub(/\r$$/, "") } \
		/^##@ / { printf "\n$(COLOUR_CYAN)%s$(COLOUR_RESET)\n", substr($$0, 5); note = ""; next } \
		/^## / { note = substr($$0, 4); next } \
		/^ *((override|export|private)[ \t]+)*[a-zA-Z0-9_.-]+[ \t]*(:|::|:::|[!?+])?=/ { \
			if (note != "") { \
				name = $$0; sub(/^ *((override|export|private)[ \t]+)*/, "", name); \
				sub(/[^a-zA-Z0-9_.-].*$$/, "", name); row(name, note) \
			} \
			note = ""; next \
		} \
		{ note = "" } \
		/^ *[a-zA-Z0-9_.-]+[ \t]*:[^#]* ## / { \
			match($$0, /[a-zA-Z0-9_.-]+/); name = substr($$0, RSTART, RLENGTH); \
			match($$0, / ## /); row(name, substr($$0, RSTART + RLENGTH)) \
		}' $(MAKEFILE_LIST)

build: mast-head ## Build this task with the included video sources
	@$(ROS_BASE) mkdir -p ros2_ws && cd ros2_ws && \
	  colcon build --base-paths ../packages ../../third_party/encoded_ros_video \
	    --packages-up-to planner mission encoded_stream_rviz

##@ Simulation and navigation
sim: ## Start Gazebo in simulation time
	@$(ROS_BASE) exec ros2 launch ./launch/sim.launch.py "robot_name:=$$ROBOT_NAME" "gui:=$$GUI"

localise: ## Start the supplied map and AMCL
	@$(ROS_BASE) exec ros2 launch ./launch/amcl.launch.py "robot_name:=$$ROBOT_NAME" "map_file:=$$MAP" "use_sim_time:=$$USE_SIM_TIME" "seed_start:=$$USE_SIM_TIME"

locate: mast-head require-robot ## Estimate a stationary field pose without a prior (field.py)
	@$(ROS_BASE) exec python3 -u scripts/locate.py

seek: mast-head require-robot ## Optional one-look localisation, supervised pivot only (field.py)
	@$(ROS_BASE) exec python3 -u scripts/locate.py --seek

mapping: ## Start RTAB-Map with AMCL stopped
	@$(ROS_BASE) exec ros2 launch ./launch/rtab.launch.py "robot_name:=$$ROBOT_NAME" "use_sim_time:=$$USE_SIM_TIME"

nav: ## Start Nav2 (LAB7_ROUTE=shortest, clearance or corridor)
	@$(ROS_OVERLAY) exec ros2 launch ./launch/nav.launch.py "robot_name:=$$ROBOT_NAME" "use_sim_time:=$$USE_SIM_TIME"

rviz: ## Open the map and navigation view
	@$(ROS_OVERLAY) exec ros2 launch ./launch/rviz.launch.py "robot_name:=$$ROBOT_NAME" "use_sim_time:=$$USE_SIM_TIME" "fixed_frame:=map"

teleop: ## Drive the robot after stopping Nav2
	@$(ROS_BASE) exec ros2 run turtlebot3_teleop teleop_keyboard --ros-args -r "cmd_vel:=/$$ROBOT_NAME/cmd_vel"

pose: ## Show the robot's position and heading in the map frame
	@$(ROS_BASE) exec ros2 run tf2_ros tf2_echo map "$$ROBOT_NAME/base_footprint"

explore: ## Fetch explore_lite and run the launch exercise
	@set -e; \
	if [ ! -d "$(EXPLORE_DIR)/.git" ]; then \
		mkdir -p "$(EXPLORE_DIR)"; \
		git -C "$(EXPLORE_DIR)" init -q; \
		git -C "$(EXPLORE_DIR)" remote add origin "$(EXPLORE_URL)"; \
	fi; \
	if [ "$$(git -C "$(EXPLORE_DIR)" rev-parse HEAD 2>/dev/null)" != "$(EXPLORE_REV)" ]; then \
		git -C "$(EXPLORE_DIR)" fetch --depth 1 origin "$(EXPLORE_REV)"; \
		git -C "$(EXPLORE_DIR)" checkout --detach FETCH_HEAD; \
	fi
	@$(ROS_BASE) cd ros2_ws && colcon build --symlink-install --packages-up-to explore_lite
	@$(ROS_OVERLAY) exec ros2 launch ./exercises/explore_starter.launch.py "robot_name:=$$ROBOT_NAME" "use_sim_time:=$$USE_SIM_TIME"

##@ Marker reading
.PHONY: note assemble
note: mast-head require-robot ## Save one stationary pose. AT=A/B1/P1/.../B3/P3/S1/S2, SESSION=slot1
	@$(ROS_MISSION) exec python3 scripts/field_notes.py capture --session "$(SESSION)" --at "$(AT)"

assemble: ## Create a NEW candidate mission from seven recorded stops. SESSION=slot1 FRUIT=apple
	@$(ROS_MISSION) exec python3 scripts/field_notes.py assemble --session "$(SESSION)" --fruit "$(FRUIT)"

mission: ## Run the marker mission. Pass MISSION_DIR for a reviewed REAL survey.
	@$(ROS_MISSION) export PYTHONPATH="$$PWD/scripts:$$PYTHONPATH" && exec ros2 run mission autonomous_search.py --ros-args \
		-r "__ns:=/$$ROBOT_NAME" -p "robot_name:=$$ROBOT_NAME" -p "use_sim_time:=$$USE_SIM_TIME"

##@ Checks
check-mission-config: ## Validate recorded mission poses and fruit without starting ROS nodes
	@$(ROS_MISSION) python3 scripts/check_mission_config.py --use-sim-time "$$USE_SIM_TIME"

.PHONY: preview-mission check-map preview-b1 drive-b1 scan-fit
.PHONY: fit-initial-pose
fit-initial-pose: mast-head require-robot ## Confirm a local AMCL pose correction while stopped at A
	@$(ROS_MISSION) exec python3 scripts/fit_initial_pose.py

scan-fit: mast-head require-robot ## Draw five stationary laser scans against the field map. Read only.
	@$(ROS_MISSION) exec python3 scripts/scan_fit.py

check-map: mast-head require-robot ## Confirm that /map equals the chosen physical raster
	@$(ROS_BASE) exec python3 scripts/field_map.py

B1_SOURCE ?= measured
preview-b1 drive-b1: mast-head require-robot
	@[[ "$(B1_SOURCE)" == reference || "$(B1_SOURCE)" == measured ]] || { echo 'B1_SOURCE=reference or measured'; exit 2; }
	@$(ROS_MISSION) exec python3 scripts/first_leg.py $(if $(filter drive-b1,$@),drive,preview) --session "$(SESSION)" $(if $(filter reference,$(B1_SOURCE)),--reference)

preview-mission: mast-head require-robot ## Check all six routes on a Nav2 costmap snapshot without sending goals
	@$(ROS_MISSION) python3 scripts/check_mission_config.py --use-sim-time "$$USE_SIM_TIME" --preview

LINK_SECONDS ?= 15
.PHONY: check-link
check-link: mast-head require-robot ## Observe delivery after localisation and CameraStream (Lab 8 shared checker).
	@$(ROS_BASE) exec python3 ../task2/scripts/check_link.py --robot-name "$$ROBOT_NAME" --camera --seconds "$(LINK_SECONDS)" --out logs/links

check-hardware: ## Check the configured TurtleBot is visible
	@$(ROS_BASE) python3 scripts/check_hardware.py "$$ROBOT_NAME"

check: ## Run the Lab 7 preflight for SIM or REAL
	@$(PYTHON) scripts/aruco.py --robot-name "$$ROBOT_NAME" \
		--use-sim-time "$$USE_SIM_TIME" \
		$(if $(strip $(CAMERA_TOPIC)),--image-topic "$$CAMERA_TOPIC" --check,--check-observations)

require-robot:
	@[[ "$$ROBOT_NAME" =~ ^tb_[A-Za-z0-9_]+$$ ]] || { printf 'Set ROBOT_NAME=tb_<NAME> in .env.\n' >&2; exit 2; }
	@[[ "$$ROS_DOMAIN_ID" =~ ^[0-9]+$$ ]] && (( 10#$$ROS_DOMAIN_ID <= 232 )) || { printf 'Set ROS_DOMAIN_ID to the assigned domain (0-232) in .env.\n' >&2; exit 2; }

require-sim:
	@[[ "$$USE_SIM_TIME" == true && "$$ROS_LOCALHOST_ONLY" == 1 ]] || { printf 'For SIM, set USE_SIM_TIME=true and ROS_LOCALHOST_ONLY=1 in .env.\n' >&2; exit 2; }

sim localise mapping nav rviz teleop pose explore mission check-hardware check: mast-head require-robot
sim explore: require-sim

ifeq ($(USE_SIM_TIME),true)
mission drive-b1: require-sim
else ifeq ($(USE_SIM_TIME),false)
mapping nav mission drive-b1: check-hardware
endif
