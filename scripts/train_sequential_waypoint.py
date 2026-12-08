"""Train PPO with seeded validation and actor transfer."""

from aerorl.utils.course_cli import train_main

if __name__ == "__main__":
    train_main("sequential_waypoint")
