# Autonomous quadrotor racing with deep reinforcement learning.

Work in progress.

Overview

AeroRL is a personal robotics project exploring reinforcement learning for autonomous quadrotor racing in simulation.

The objective is to train a quadrotor to fly through a sequence of gates while respecting the dynamics and control constraints of the vehicle.

The project has two main goals:

* understand the fundamentals of quadrotor dynamics and control;
* investigate how reinforcement learning can be used for low-level autonomous flight.

Existing simulation, vehicle models and standard control components are reused whenever possible. The focus is on the parts relevant to learning-based robotics: control interfaces, state representation, reward design, curriculum learning and evaluation.

Approach

The project uses an existing Crazyflie quadrotor model in PyBullet.

Before training the reinforcement learning policy, several basic experiments will be used to study:

* rotor thrust and motor mixing;
* collective thrust;
* roll, pitch and yaw control;
* hover equilibrium;
* body and world coordinate frames;
* actuator limits;
* classical cascaded PID control.

The reinforcement learning policy will then control the vehicle using collective thrust and body torques:

[T, τx, τy, τz]

The policy observes the quadrotor state together with the relative pose of the upcoming racing gates.

Training will progressively move from basic flight tasks to complete gate sequences.

Reinforcement Learning

The initial algorithm is Proximal Policy Optimization (PPO).

The learning problem will include:

* continuous control;
* progress toward the next gate;
* gate traversal;
* collision and flight constraints;
* time-efficient racing;
* curriculum learning.

Training and evaluation tracks will be kept separate to measure whether the learned policy can generalize beyond a single predefined course.

Stack

* Python
* PyTorch
* Gymnasium
* Stable-Baselines3
* PyBullet
* gym-pybullet-drones
* Crazyflie 2.x model

Evaluation

The final policy will be evaluated using metrics such as:

* track completion rate;
* gate traversal success rate;
* lap time;
* collision rate;
* performance on unseen tracks.

Additional robustness experiments may include changes in initial conditions and simulated disturbances.

Research Inspiration

This project is inspired by research on autonomous drone racing and learning-based agile flight, including:

* Song et al., Autonomous Drone Racing with Deep Reinforcement Learning, 2021
* Kaufmann et al., Champion-level Drone Racing using Deep Reinforcement Learning, Nature, 2023
* Song et al., Reaching the Limit in Autonomous Racing: Optimal Control versus Reinforcement Learning, Science Robotics, 2023
* Sun et al., Curriculum Reinforcement Learning for Quadrotor Racing with Random Obstacles, ICRA, 2026

AeroRL is not intended to reproduce one specific paper. Instead, it uses these works as guidance for a smaller experimental project focused on quadrotor control and reinforcement learning.

## Status and roadmap

| Milestone | Evidence |
|---|---|
| Crazyflie fundamentals and motor allocation | Installed-model dynamics, motor geometry and saturation checked in PyBullet. [Fundamentals](docs/drone_fundamentals.md), [motor allocation](docs/motor_allocation.md) |
| PPO hover | A trained checkpoint settled on 20/20 held-out eight-second cases with small reset perturbations. [Hover experiments](docs/rl_hover.md) |
| PPO single waypoint | The selected fine-tuned model and the unmodified hover policy both completed 50/50 medium cases. On harder cases the scores were 40/50 and 47/50. [Waypoint experiments](docs/rl_waypoint.md) |
| Consecutive waypoints | Stop-and-go and fly-through modes, regression tests and smoke training. Existing policies completed a nominal straight sequence in lightweight evaluation. [Sequential waypoints](docs/rl_sequential_waypoint.md) |
| Ordered gate racing | Physics-tick crossing/contact checks, fixed and randomized courses, laps, checkpoint transfer and robustness tools. Coverage includes automated checks, training smoke runs and a short single-gate GUI check. [Racing](docs/rl_racing.md), [tracks](docs/racing_tracks.md) |
| Next experiments | Measure sequential reliability, train a single wide gate, then promote validated policies through the track stages. Racing performance from trained policies remains to be established. [Validation plan](docs/racing_validation_plan.md) |
